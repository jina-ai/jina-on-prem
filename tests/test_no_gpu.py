"""No-GPU regression tests for jina-on-prem.

Run from any directory:
    REPO=/path/to/jina-on-prem python3 -m unittest -v tests/test_no_gpu.py

Requires only: numpy, pillow, torch (CPU), PyYAML.  FastAPI/vLLM/sentence-transformers
are intentionally not imported; these tests target catalog, CLI, licensing, media,
wire-contract helpers, and static deployment manifests.
"""
import base64
import gzip
import importlib.util
import io
import json
import os
import pathlib
import re
import socket
import sys
import tempfile
import types
import unittest

REPO = pathlib.Path(os.environ.get("REPO", pathlib.Path(__file__).resolve().parents[1])).resolve()
SERVER = REPO / "server"
sys.path.insert(0, str(SERVER))
os.environ.setdefault("JINA_MODEL_ID", "jina-embeddings-v5.1-omni-small")

import catalog  # noqa: E402
import errors  # noqa: E402
import license as jina_license  # noqa: E402


def load_cli():
    spec = importlib.util.spec_from_file_location("jina_on_prem_cli", REPO / "jina-on-prem.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def catalog_models():
    return json.loads((REPO / "models" / "catalog.json").read_text())["models"]


class CatalogContractTests(unittest.TestCase):
    def test_every_model_loads_and_every_runtime_is_served(self):
        import families
        for m in catalog_models():
            with self.subTest(model=m["id"]):
                spec = catalog.spec_for(m["id"])
                fam = families.family_for(spec)
                self.assertEqual(spec.id, m["id"])
                self.assertTrue(callable(getattr(fam, "load", None)))

    def test_license_category_is_known(self):
        valid = set(jina_license.CATEGORIES)
        for m in catalog_models():
            with self.subTest(model=m["id"]):
                self.assertIn(m.get("license_category"), valid)

    def test_every_hf_repo_resolves_through_spec_for(self):
        """`serve --model <id>` passes hf_repo to the server, which calls spec_for()."""
        for m in catalog_models():
            with self.subTest(model=m["id"]):
                self.assertEqual(catalog.spec_for(m["hf_repo"]).id, m["id"])

    def test_documented_tasks_match_task_enum(self):
        for m in catalog_models():
            enum = m.get("task_enum") or []
            if not enum:
                continue
            enum_bases = {x.partition(".")[0] for x in enum}
            for task in m.get("tasks", []):
                with self.subTest(model=m["id"], task=task):
                    self.assertIn(task, enum_bases)

    def test_vllm_multimodal_declares_image_limit(self):
        import vllm_serving
        for m in catalog_models():
            if not m["runtime"].startswith("vllm_"):
                continue
            spec = catalog.spec_for(m["id"])
            if spec.modality == "multimodal":
                with self.subTest(model=m["id"]):
                    self.assertGreaterEqual(vllm_serving.image_limit(spec), 1)
            if spec.vllm:
                with self.subTest(model=m["id"], block="serving"):
                    vllm_serving.serving_config((spec.vllm or {}).get("serving"))

    def test_code_embedding_published_task_is_qa(self):
        m = next(x for x in catalog_models() if x["id"] == "jina-code-embeddings-1.5b")
        self.assertIn("qa", m["tasks"])
        self.assertNotIn("techqa", m["tasks"])


class LicenseGateTests(unittest.TestCase):
    def setUp(self):
        self._env = dict(os.environ)
        os.environ.pop("JINA_LICENSE_MODE", None)
        os.environ.pop("JINA_LICENSE_ENFORCE", None)
        os.environ.pop("JINA_LICENSE_GRACE_DAYS", None)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)

    def test_warn_is_fail_open_without_key(self):
        d = jina_license.decide("", "jina-embeddings-v5-text-nano")
        self.assertTrue(d["allow"])
        self.assertEqual(d["mode"], "warn")

    def test_enforce_blocks_missing_key_but_allows_category_match(self):
        os.environ["JINA_LICENSE_MODE"] = "enforce"
        self.assertFalse(jina_license.decide("", "jina-embeddings-v5-text-nano")["allow"])
        key = jina_license.issue("acme", 30, category="text")
        self.assertTrue(jina_license.decide(key, "jina-embeddings-v5-text-nano")["allow"])
        self.assertEqual(jina_license.decide(key, "jina-reranker-v3")["reason"], "model_not_licensed")

    def test_expiry_grace_and_strict_cutoff(self):
        os.environ["JINA_LICENSE_MODE"] = "enforce"
        key = jina_license.issue("acme", -1, model="*")
        self.assertTrue(jina_license.decide(key, "jina-embeddings-v5-text-nano")["allow"])
        os.environ["JINA_LICENSE_GRACE_DAYS"] = "0"
        d = jina_license.decide(key, "jina-embeddings-v5-text-nano")
        self.assertFalse(d["allow"])
        self.assertEqual(d["reason"], "license_expired")


class CliBehaviorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cli = load_cli()

    def test_list_json_is_catalog(self):
        models = self.cli.load_catalog()
        self.assertEqual(len(models), len(catalog_models()))

    def test_deploy_runs_with_shm_size(self):
        """vLLM models need >64MB /dev/shm; the CLI must pass --shm-size like compose/verify do."""
        with tempfile.TemporaryDirectory(dir=REPO.parent) as td:
            bundle = pathlib.Path(td) / "fake.tar.gz"
            bundle.write_bytes(gzip.compress(b"not a real image"))
            calls = []

            class R:
                returncode = 0
                stdout = "Loaded image: jina/jina-decision-v1:gpu\n"
                stderr = ""

            def fake_run(cmd, **kw):
                calls.append(list(cmd))
                if len(calls) == 2:
                    R.stdout = "container123456\n"
                return R()

            orig = self.cli.subprocess.run
            orig_docker = self.cli.check_docker
            self.cli.subprocess.run = fake_run
            self.cli.check_docker = lambda: None
            try:
                args = types.SimpleNamespace(image=str(bundle), port=18089, gpu=True,
                                             detach=True, name=None)
                with self.assertRaises(SystemExit):
                    self.cli.cmd_deploy(args)
            finally:
                self.cli.subprocess.run = orig
                self.cli.check_docker = orig_docker
            run_cmd = calls[1]
            self.assertIn("--shm-size=2g", run_cmd)

    def test_cmd_serve_passes_catalog_id_not_quantized_repo_id(self):
        captured = {}

        class R:
            returncode = 0

        def fake_run(cmd, **kw):
            captured["cmd"] = cmd
            captured["env"] = kw.get("env")
            return R()

        orig_run = self.cli.subprocess.run
        orig_check = self.cli.check_packages
        self.cli.subprocess.run = fake_run
        self.cli.check_packages = lambda model: True
        try:
            args = types.SimpleNamespace(model="jina-decision-v1", local_path=None,
                                         port=18090, device="cpu")
            with self.assertRaises(SystemExit):
                self.cli.cmd_serve(args)
        finally:
            self.cli.subprocess.run = orig_run
            self.cli.check_packages = orig_check
        self.assertEqual(captured["env"]["JINA_MODEL_ID"], "jina-decision-v1")

    def test_cmd_serve_propagates_server_failure(self):
        class R:
            returncode = 3

        orig_run = self.cli.subprocess.run
        orig_check = self.cli.check_packages
        self.cli.subprocess.run = lambda cmd, **kw: R()
        self.cli.check_packages = lambda model: True
        try:
            args = types.SimpleNamespace(model="jina-embeddings-v5-text-nano",
                                         local_path=None, port=18091, device="cpu")
            with self.assertRaises(SystemExit) as ctx:
                self.cli.cmd_serve(args)
        finally:
            self.cli.subprocess.run = orig_run
            self.cli.check_packages = orig_check
        self.assertEqual(ctx.exception.code, 3)


class MediaAndWireContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import media
        cls.media = media

    def test_inline_png_bound_and_shape(self):
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        out = self.media._parse_content_part(
            {"type": "image_base64", "image_base64": {"base64": b64, "mime_type": "image/png"}}
        )
        self.assertEqual(len(out), 1)
        self.assertFalse(self.media.is_media({"type": "text", "text": "hi"}))
        self.assertTrue(self.media.is_media({"type": "image_url", "image_url": {"url": "data:..."}}))

    def test_media_size_cap_raises_413(self):
        old = self.media.MAX_MEDIA_BYTES
        self.media.MAX_MEDIA_BYTES = 4
        try:
            with self.assertRaises(errors.PayloadTooLarge):
                self.media._decode_b64(base64.b64encode(b"12345").decode())
        finally:
            self.media.MAX_MEDIA_BYTES = old

    def test_serving_config_refuses_unknown_keys(self):
        import vllm_serving
        with self.assertRaises(ValueError):
            vllm_serving.serving_config({"not_a_key": True})
        with self.assertRaises(ValueError):
            vllm_serving.serving_config({"repetition_detection": {"max_pattern_size": 5}})

    def test_decision_contract_with_transformers(self):
        try:
            from transformers.decision.configuration_utils import DecisionConfig
            from transformers.decision.template_utils import parse_questions
        except ImportError:
            self.skipTest("transformers.decision unavailable")
        cfg = DecisionConfig(labels={"choice": [f"C{i}" for i in range(255)]})
        qs = parse_questions({
            "team": {"type": "choice", "instructions": "Which?",
                     "criteria": {"billing": "Charges", "support": "Tech"}},
            "blocked": {"type": "noul", "instructions": "Blocked?"},
            "severity": {"type": "score", "instructions": "Severity?",
                         "criteria": ["none", "low", "moderate", "high", "critical"]},
        }, cfg)
        self.assertEqual([q.type for q in qs], ["choice", "noul", "score"])
        ans_choice = qs[0].answer([0.1, 0.9])
        ans_noul = qs[1].answer([0.2, 0.8])
        ans_score = qs[2].answer([0.05, 0.1, 0.15, 0.6, 0.1])
        self.assertAlmostEqual(sum(ans_choice["probabilities"].values()), 1.0)
        self.assertEqual(set(ans_score["probabilities"]), {"0", "1", "2", "3", "4"})
        self.assertTrue(0.0 <= ans_noul["noul"] <= 1.0)


class DeploymentManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import yaml
        cls.yaml = yaml

    def test_verify_offline_static_guards(self):
        text = (REPO / "verify-offline.sh").read_text()
        for needle in ("--network none", "--shm-size=2g", "/v1/decisions", "/v1/chat/completions"):
            self.assertIn(needle, text)

    def test_verify_offline_probes_multimodal_embeddings(self):
        text = (REPO / "verify-offline.sh").read_text()
        embeddings_branch = text.split('if endpoint == "/v1/embeddings":', 1)[1].split("elif endpoint", 1)[0]
        self.assertTrue(
            'multimodal' in embeddings_branch and "image" in embeddings_branch,
            "verify-offline embeddings probe only sends text; omni v5.1 image/audio/PDF paths are untested",
        )

    def test_compose_services_share_dev_shm(self):
        for name in ("docker-compose.yml", "docker-compose.multi.yml", "docker-compose.replicas.yml"):
            doc = self.yaml.safe_load((REPO / name).read_text())
            for svc_name, svc in doc["services"].items():
                if svc_name == "nginx":
                    continue
                with self.subTest(file=name, service=svc_name):
                    self.assertIn("shm_size", svc)

    def test_replicas_nginx_is_pinned_and_offline_loadable(self):
        doc = self.yaml.safe_load((REPO / "docker-compose.replicas.yml").read_text())
        image = doc["services"]["nginx"]["image"]
        self.assertIn("@sha256:", image)
        self.assertNotIn("alpine", image.split("@")[0])  # no floating tag

    def test_k8s_has_startup_or_slow_liveness_and_security_context(self):
        docs = [d for d in self.yaml.safe_load_all((REPO / "k8s" / "jina-on-prem.yaml").read_text()) if d]
        dep = next(d for d in docs if d["kind"] == "Deployment")
        c = dep["spec"]["template"]["spec"]["containers"][0]
        self.assertIn("securityContext", c)
        probes = c.get("startupProbe") or {}
        self.assertTrue(probes, "liveness/readiness share /health; no startupProbe for slow model loads")


def markdown_table_rows(path):
    """Yield (model id, row dict) from markdown tables with Params and VRAM columns."""
    header = None
    for line in path.read_text().splitlines():
        if line.startswith("|") and "Params" in line and "VRAM" in line:
            header = [c.strip() for c in line.strip("|").split("|")]
            continue
        if header is None:
            continue
        if not line.startswith("|"):
            header = None
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != len(header):
            continue
        model = re.match(r"`([^`]+)`", cells[0])
        if model:
            yield model.group(1), dict(zip(header, cells))


class CatalogAndDocsContractTests(unittest.TestCase):
    def test_decision_catalog_is_nvfp4_and_32k(self):
        m = next(x for x in catalog_models() if x["id"] == "jina-decision-v1")
        self.assertEqual(m["hf_repo"], "jinaai/jina-decision-v1-nvfp4")
        engine = m["vllm"]["engine"]
        self.assertEqual(engine["max_model_len"], 32768)
        self.assertEqual(engine["max_num_seqs"], 8)
        self.assertIs(engine["enforce_eager"], True)
        self.assertAlmostEqual(engine["gpu_memory_utilization"], 0.94)

    def test_vllm_models_are_gpu_only(self):
        for m in catalog_models():
            if m["runtime"].startswith("vllm_"):
                with self.subTest(model=m["id"]):
                    self.assertEqual(set((m.get("prebuilt_versions") or {}).keys()), {"gpu"})

    def test_catalog_invariants(self):
        import families
        ids, repos = set(), set()
        for m in catalog_models():
            with self.subTest(model=m["id"]):
                self.assertNotIn(m["id"], ids)
                self.assertNotIn(m["hf_repo"], repos)
                ids.add(m["id"])
                repos.add(m["hf_repo"])
                self.assertRegex(m.get("revision", ""), r"^[0-9a-f]{40}$")
                fam = families.family_for(catalog.spec_for(m["id"]))
                self.assertEqual(m["api_endpoint"], fam.endpoint)
                dims = m.get("matryoshka_dims")
                if dims:
                    self.assertEqual(sorted(dims), dims)
                    self.assertEqual(dims[-1], m["output_dim"])
                if m.get("pdf"):
                    self.assertEqual(set(m["pdf"]), {"dpi", "max_pages", "max_bytes", "max_decoded_bytes"})

    def test_v51_release_metadata(self):
        models = {m["id"]: m for m in catalog_models()}
        for mid in ("jina-embeddings-v5.1-omni-small", "jina-embeddings-v5.1-omni-nano"):
            with self.subTest(model=mid):
                self.assertEqual(models[mid]["paper"], "https://arxiv.org/abs/2612.31221")
        self.assertIn(768, models["jina-embeddings-v5.1-omni-small"]["matryoshka_dims"])
        self.assertIn(768, models["jina-embeddings-v5-omni-small"]["matryoshka_dims"])

    def test_model_catalog_table_matches_catalog(self):
        by_id = {m["id"]: m for m in catalog_models()}
        rows = dict(markdown_table_rows(REPO / "docs" / "Model-Catalog.md"))
        self.assertEqual(set(rows), set(by_id))
        for mid, row in rows.items():
            m = by_id[mid]
            with self.subTest(model=mid):
                self.assertEqual(row["Params"], m["parameters"])
                self.assertEqual(row["VRAM"], f"~{m['vram_gb']}GB")
                self.assertEqual(row["Modality"], m["modality"])
                self.assertEqual(row["License"], m["license"])
                self.assertEqual(row["License category"], f"`{m['license_category']}`")
                if mid == "jina-decision-v1":
                    self.assertEqual(row["Context"], "32K per question (256K native)")
                else:
                    ctx = m["context"]
                    expected = f"{ctx // 1024}K" if ctx >= 1024 and ctx % 1024 == 0 else str(ctx)
                    self.assertEqual(row["Context"], expected)
                dim, md = m.get("output_dim"), m.get("matryoshka_dims")
                if dim is None:
                    expected_out = "-"
                elif md:
                    expected_out = f"{dim} (matryoshka: {min(md)}-{max(md)})"
                else:
                    expected_out = str(dim)
                self.assertEqual(row["Output"], expected_out)
                for variant in (m.get("prebuilt_versions") or {}):
                    self.assertIn(f"[{variant}]", row["Prebuilt"])

    def test_readme_and_cheatsheet_headline_tables_match_catalog(self):
        by_id = {m["id"]: m for m in catalog_models()}
        for rel in ("README.md", "docs/Cheat-Sheet.md"):
            rows = list(markdown_table_rows(REPO / rel))
            self.assertTrue(rows, f"no headline table found in {rel}")
            for mid, row in rows:
                with self.subTest(file=rel, model=mid):
                    self.assertIn(mid, by_id)
                    m = by_id[mid]
                    self.assertEqual(row["Params"], m["parameters"])
                    self.assertEqual(row["VRAM"], f"~{m['vram_gb']}GB")

    def test_stale_decision_drift_claims_are_gone(self):
        for rel in ("README.md", "docs/FAQ.md", "docs/API-Reference.md"):
            text = (REPO / rel).read_text()
            with self.subTest(file=rel):
                for stale in ("about 0.02", "0.2 under load", "sampled numerical model"):
                    self.assertNotIn(stale, text)
                for current in ("0.03", "0.40", "prefer `choice` over `noul`"):
                    self.assertIn(current, text)

    def test_security_doc_does_not_claim_text_only_models_fetch(self):
        text = (REPO / "docs" / "Security-And-Hardening.md").read_text()
        self.assertNotIn("can still fetch", text)
        self.assertNotIn("text-only models still parse", text)
        self.assertIn("before it decodes or fetches", text)

    def test_document_extraction_scope_and_cloud_connect(self):
        for rel in ("docs/FAQ.md", "docs/Elasticsearch-Integration.md"):
            text = (REPO / rel).read_text()
            with self.subTest(file=rel):
                for needle in ("document_extraction", "jina-ocr-v1", "Cloud Connect", "air-gapped"):
                    self.assertIn(needle, text)

    def test_v51_compatibility_and_parameter_clarification(self):
        faq = (REPO / "docs" / "FAQ.md").read_text()
        self.assertIn("share the vector space", faq)
        self.assertIn("1.56B", faq)
        self.assertIn("0.95B", faq)


class AirgapProbeTests(unittest.TestCase):
    def _branch(self):
        text = (REPO / "verify-offline.sh").read_text()
        return text, text.split('if endpoint == "/v1/embeddings":', 1)[1].split("elif endpoint", 1)[0]

    def test_media_probes_are_gated_by_omni(self):
        _, branch = self._branch()
        self.assertIn('if "omni" in', branch)
        gate = branch.index('if "omni" in')
        self.assertLess(gate, branch.index('probes["audio"]'))
        self.assertLess(gate, branch.index('probes["pdf"]'))

    def test_probe_asserts_cuda_when_gpu_requested(self):
        text, _ = self._branch()
        self.assertIn('-e VERIFY_GPU="${GPU:-0}"', text)
        self.assertIn('health.get("device") != "cuda"', text)

    def test_probe_covers_every_catalog_endpoint(self):
        text, _ = self._branch()
        branches = set(re.findall(r'(?:if|elif) endpoint == "([^"]+)"', text))
        self.assertEqual(branches, {m["api_endpoint"] for m in catalog_models()})
