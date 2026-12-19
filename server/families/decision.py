"""Decision models served by an in-process vLLM ``LLM``.

`jina-decision-v1` is not a chat model: each question becomes one prompt whose
next token is a marker from the checkpoint's marker table, and the answer is a
softmax over the marker logits at the serving temperature. The checkpoint
ships the vLLM plugin and prompt preparation code (`decision_vllm.py`,
`modeling.py`); this family owns the engine lifecycle and calls that code with
the exact scoring path the model card documents.

The engine is the synchronous ``vllm.LLM``, not the ``AsyncLLM`` the chat
family uses: `decision_vllm.decide` runs one `generate` over a batch of
single-token prompts and reads marker logprobs back, which is that interface.
Route handlers are synchronous, so requests arrive on the threadpool and
``engine._MODEL_LOCK`` keeps one request on the engine at a time.
"""

import asyncio
import json
import logging
import os
import pathlib
import sys

from config import settings

from . import Family

logger = logging.getLogger(__name__)


class VllmDecisionFamily(Family):
    verb, kind, endpoint = "decide", "decision", "/v1/decisions"

    def __init__(self, spec):
        super().__init__(spec)
        self.engine = None
        self.decision = None
        self.modeling = None
        self.model_path = None
        self.max_model_len = None
        self._vocab_size = None

    # --- lifecycle ---------------------------------------------------------

    def load(self) -> None:
        # Not ``Family.load``: the hooks it runs after ``_load`` probe a
        # Transformers model this family never holds.
        self._load()

    def _load(self) -> None:
        from vllm_plugin import snapshot_dir

        self.model_path = snapshot_dir(self.spec.hf_repo)
        if self.model_path not in sys.path:
            sys.path.insert(0, self.model_path)
        # EngineCore runs in its own process, and `decision_vllm` names its
        # module by bare name; vllm_plugin's entry point does the same there.
        parts = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        if self.model_path not in parts:
            os.environ["PYTHONPATH"] = os.pathsep.join([self.model_path, *parts])

        import decision_vllm
        import modeling

        self.decision = decision_vllm
        self.modeling = modeling
        # transformers' generic DecisionConfig defaults choice labels to 26
        # letters, but jina-decision-v1's marker head carries 255 choice rows
        # and its prompt renderer indexes those markers directly. Seed a label
        # list long enough for the API's 255-option ceiling; labels are only
        # checked for length, not rendered.
        from transformers.decision.configuration_utils import DecisionConfig

        labels = {"choice": [f"C{i}" for i in range(255)]}
        modeling.DecisionConfig = lambda: DecisionConfig(labels=labels)

        config = json.loads((pathlib.Path(self.model_path) / "config.json").read_text())
        text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
        self._vocab_size = text.get("vocab_size")

        # The architecture is registered by the general plugin in every spawned
        # process too; calling it here as well makes plain `serve` mode work
        # without the image's plugin package installed.
        decision_vllm.register()

        from vllm import LLM
        from transformers import AutoTokenizer

        kwargs = self.engine_kwargs()
        self.max_model_len = kwargs.get("max_model_len") or self.spec.context
        self.engine = LLM(**kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        logger.info(
            f"Loaded {self.spec.hf_repo} as {type(self).__name__} on vLLM "
            f"(max_model_len={self.max_model_len})"
        )

    def engine_kwargs(self) -> dict:
        """``decision_vllm.vllm_llm_kwargs``, with the catalog's engine block
        overlaid. The marker head needs raw logits and the untied head that the
        plugin's ``hf_overrides`` installs; those come from the checkpoint's
        own helper rather than from a copied dict here.

        The catalog sets ``max_logprobs: 0``: the decisions endpoint never
        exposes logprobs, and at ``-1`` vLLM's KV-sizing warmup asks for
        full-vocab prompt logprobs for every token (512 MiB at 512 batched
        tokens), which a 24 GB card cannot spare after allocating the KV cache.
        The marker scores travel as ``logprob_token_ids``, which vLLM bounds by
        ``MAX_LOGPROB_TOKEN_IDS`` (256) independently of ``max_logprobs``.
        """
        block = dict((self.spec.vllm or {}).get("engine") or {})
        max_num_seqs = block.pop("max_num_seqs", 32)
        max_num_batched_tokens = block.pop("max_num_batched_tokens", 2048)
        max_model_len = block.pop("max_model_len", None)
        dtype = "bfloat16" if settings.dtype in ("bfloat16", "bf16") else "float16"
        kwargs = self.decision.vllm_llm_kwargs(
            self.model_path,
            max_model_len=max_model_len,
            dtype=dtype,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            **block,
        )
        if settings.gpu_memory_fraction is not None:
            kwargs["gpu_memory_utilization"] = settings.gpu_memory_fraction
        return kwargs

    async def warmup(self) -> None:
        """Run one tiny decision so the marker-token setup and kernel warm-up
        finish before the container reports ready."""
        await asyncio.to_thread(
            self.decide,
            {
                "state": "Warm-up.",
                "questions": {
                    "ok": {"type": "noul", "instructions": "Is this a warm-up?"}
                },
            },
        )

    def alive(self) -> bool:
        return self.engine is not None and not getattr(self.engine, "errored", False)

    def shutdown(self) -> None:
        if self.engine is None:
            return
        try:
            # vLLM's bounded teardown; interpreter-exit finalizers can stall.
            self.engine.llm_engine.engine_core.shutdown()
        except Exception as exc:  # noqa: BLE001 - shutdown must not mask exit
            logger.warning(f"Engine shutdown raised {type(exc).__name__}: {exc}")

    # --- inference ---------------------------------------------------------

    def decide(self, request: dict) -> tuple[dict, int, int]:
        """Answer every question in ``request``.

        Returns ``(answers, input_tokens, output_tokens)``. Token counts come
        from the same prompt preparation `decide` uses: one prompt per question
        and one generated marker token per question.
        """
        prompts = self.modeling.prepare_decision_inputs(
            request, self.tokenizer, self._vocab_size
        )
        input_tokens = 0
        longest = 0
        for inputs, _questions in prompts:
            mask = inputs.get("attention_mask")
            length = int(mask.sum()) if mask is not None else int(inputs["input_ids"].numel())
            input_tokens += length
            longest = max(longest, length)
        if self.max_model_len and longest > self.max_model_len:
            raise ValueError(
                f"A question and its state reach {longest} tokens, above this "
                f"model's maximum of {self.max_model_len} tokens. Split the "
                f"state or shorten the question."
            )
        answers = self.decision.decide(self.engine, request, tokenizer=self.tokenizer)
        return answers, input_tokens, len(prompts)
