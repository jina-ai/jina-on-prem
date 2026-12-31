How jina-on-prem compares to common alternatives.

```mermaid
flowchart TB
    classDef use fill:#F5EFE2,stroke:#12233F,color:#12233F
    classDef skip fill:#FFFFFF,stroke:#7A8591,color:#12233F

    Q{Workload?} --> E[Embeddings, reranking or decisions]
    Q --> D[Document OCR
with jina-ocr-v1]
    Q --> R[HTML to Markdown
with ReaderLM]
    Q --> C[General LLM chat / generation]

    E --> Air[Use jina-on-prem]:::use
    D --> Air
    R --> Air
    C --> O[Use Ollama or vLLM]:::skip

    Air --> N{Network?}
    N -- truly offline --> Bun[Bundle phase + ship .tar.gz]
    N -- private VPC, OK to reach internet --> Hosted[Use api.jina.ai directly]:::skip
```

## jina-on-prem vs Ollama

**Ollama** is a great LLM server. It loads GGUF/Q4 quantized chat models and exposes a chat API.

| | Ollama | jina-on-prem |
|---|---|---|
| Workload | LLM chat / generation | embeddings, reranking, ReaderLM, document OCR, decisions |
| Model format | GGUF (llama.cpp) | full PyTorch / SentenceTransformers |
| Quantization story | aggressive (Q4_K_M is default) | original precision except cataloged quantized checkpoints such as decision NVFP4 |
| Out-of-the-box embeddings | yes, general-purpose models | yes, Jina v5/v4/v3 |
| Out-of-the-box reranking | no | yes (`/v1/rerank`) |
| Multi-schema API | Ollama native + OpenAI-compatible | Jina + OpenAI + Cohere + Gemini + Voyage |
| Air-gap story | run offline, but you still pull models from ollama.com | full air-gap bundling |
| Sweet spot | LLM chat at the edge | embeddings + reranking in regulated environments |

**Use Ollama for LLM chat. Use jina-on-prem for embeddings/reranking.** Run both on the same host if you need both.

## jina-on-prem vs vLLM

**vLLM** is a high-throughput LLM inference server with PagedAttention, continuous batching, etc.

| | vLLM | jina-on-prem |
|---|---|---|
| Workload | LLM chat at scale; also serves some embedding and reranking models | embeddings, reranking, document OCR, decisions |
| Throughput optimization | PagedAttention, continuous batching | batched forward passes, plus a server-side dynamic batcher on `:gpu-opt`; vLLM's continuous batching for `jina-ocr-v1` and `jina-decision-v1` |
| Multi-GPU sharding | tensor parallelism, pipeline parallelism | one model per container |
| OpenAI compat | yes (chat completions, embeddings) | yes (embeddings, chat completions) |
| Air-gap story | works offline if you preload, no toolchain | full bundle-and-transfer toolchain |
| Multimodal | growing (image-text models) | yes (omni audio/video/PDF, clip text+image, v4 text+image; reranker-m0 is served text-only here) |

jina-on-prem serves embeddings and reranking on its own runtime, and adds the multi-schema API, offline bundling and the license gate on top. It uses vLLM for `jina-ocr-v1` and `jina-decision-v1`, on an in-process engine behind the same port, license gate and air-gap bundle as every other model, so you do not run vLLM yourself to get them.

## jina-on-prem vs ONNX export

**ONNX** lets you export a PyTorch model to a portable runtime and serve via onnxruntime.

| | ONNX export | jina-on-prem |
|---|---|---|
| Runtime size | small (no PyTorch) | larger (full PyTorch + deps) |
| Inference speed | often faster on CPU | comparable to PyTorch |
| Model fidelity | depends on export quality - LoRA adapters and custom code paths often break | runs the upstream reference code unmodified |
| Quantization | INT8 supported | possible at build time, not the default |
| Custom code (Jina's modeling_*.py) | usually drops | kept |
| Multi-schema API wrapping | DIY | included |
| Update cycle | re-export per upstream | rebundle |

**Use ONNX when you've validated the export matches the reference output and you need the smallest footprint.** Use jina-on-prem when you want the published model's own reference code and don't want to maintain an export pipeline.

## jina-on-prem vs hosted Jina API (api.jina.ai)

**api.jina.ai** is Jina's hosted inference endpoint, and the easiest path if your deployment can reach the internet.

| | Hosted (api.jina.ai) | jina-on-prem |
|---|---|---|
| Time to first request | under 1 minute (API key + curl) | minutes (pull + run) to hours (bundle) |
| Data leaves your network | yes | no |
| Works with no internet | no | yes |
| Per-request cost | pay-as-you-go | hardware only |
| Latency | network RTT to Jina | localhost / LAN |
| Audit story | vendor compliance | you own the artifact |
| You hold the weights | no | yes |

**Use the hosted API if your deployment can reach `api.jina.ai` and per-request billing suits you.** Use jina-on-prem when it cannot, or when the data must not leave your network.

## jina-on-prem vs custom Docker image (DIY)

You could build your own Docker image with HF transformers and the model weights. What does jina-on-prem add?

- **Pinned deps per model**, readable straight out of `models/catalog.json`
- **Multi-schema API** (Jina + OpenAI + Cohere + Gemini + Voyage) - the adapters in `server/adapters/`, error envelopes included, that you don't have to write
- **Patched custom code** for offline use (delete model repo requirements.txt, monkeypatch `trust_remote_code`)
- **Tested workflow** for every catalog model, including omni multimodal, Qwen3-based rerankers, ColBERT, ReaderLM, OCR and decision models on vLLM
- **Maintained**: when upstream changes break a model, the catalog is updated and a new bundle is shipped

DIY is a valid path if you're customizing heavily. jina-on-prem is the curated default.

## When to use what - decision tree

```mermaid
flowchart TD
    A[What does the deployment need?]
    A --> B{Workload}
    B -- Embeddings, reranking or OCR --> C{Internet OK?}
    B -- LLM chat --> D[Ollama or vLLM]
    C -- yes --> E[api.jina.ai
hosted]
    C -- no --> F[jina-on-prem]
    F --> G{Footprint constraint?}
    G -- minimum --> H[ONNX export
custom runtime]
    G -- standard --> I[jina-on-prem
default]
```

## Evaluation guide

The fastest "show me it works" path:

1. Pull `jina-embeddings-v5-text-nano:cpu` from GHCR (5 min)
2. `docker run` on a laptop or test VM
3. `curl /v1/embeddings`
4. Open `/docs` (FastAPI swagger UI) to see all 5 schemas

To compare models side by side: build a `.tar.gz` for a second model (another v5 variant, or a reranker) using the same workflow. Different bundle = different model, same runtime contract.

## Next

- [Why On-Prem](Why-On-Prem) - when air-gap is the right choice
- [Deployment Patterns](Deployment-Patterns) - applied playbooks
- [Sizing & Hardware](Sizing-And-Hardware) - capacity for the chosen path
