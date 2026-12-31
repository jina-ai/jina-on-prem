The [Model Catalog](Model-Catalog) lists every model; most deployments use one of the handful in this decision tree.

```mermaid
flowchart TD
    A[What is the use case?] --> B{Just text?}
    B -- yes --> C{Multilingual?}
    B -- no --> D{Modalities?}
    C -- smaller host, latency matters --> M1[jina-embeddings-v5-text-nano
239M, ~2GB VRAM]
    C -- 119+ languages, quality matters --> M2[jina-embeddings-v5-text-small
677M, ~3GB VRAM]
    C -- need 32K context --> M3[jina-embeddings-v5-text-small
32K context]
    D -- text + image --> M4[jina-clip-v2
865M, ~4GB VRAM]
    D -- text + image + audio + video --> M5[jina-embeddings-v5.1-omni-small
2.13B, ~8GB VRAM]
    D -- code --> M6[jina-code-embeddings-1.5b
1.5B, ~4GB VRAM]

    A --> E{Reranking?}
    E -- top quality --> R1[jina-reranker-v3.5
0.6B, ~3GB VRAM, 128K context]
    E -- RAM-limited CPU host --> R3[jina-reranker-v3
597M, ~3GB VRAM]
    E -- fastest --> R2[jina-reranker-v1-turbo-en
37.8M, CPU OK]

    A --> F{HTML/document cleanup?}
    F -- yes --> RD1[ReaderLM-v2
1.54B, 512K context]

    A --> G{Scanned pages to text?}
    G -- yes --> OCR1[jina-ocr-v1
3.4B, ~24GB VRAM, GPU only]

    A --> H{Closed decisions over text?}
    H -- yes --> DEC1[jina-decision-v1
25.2B MoE, ~24GB VRAM, GPU only]
```

## Quick reference by use case

| Use case | Model | Why |
|---|---|---|
| First demo / proof of concept | `jina-embeddings-v5-text-nano` | smallest, fastest to bundle, CPU works |
| Production multilingual semantic search | `jina-embeddings-v5-text-small` | 119+ languages, task-aware, 32K context |
| Replacement for hosted text embeddings | `jina-embeddings-v5-text-nano` | 768-dim, CPU-friendly, credible quality |
| Multimodal RAG (PDFs with images) | `jina-embeddings-v5.1-omni-small` | image + text in same space; `jina-embeddings-v5-omni-small` remains available; `jina-embeddings-v4` is Legacy |
| Image search | `jina-clip-v2` | optimized for text + image |
| Code search | `jina-code-embeddings-1.5b` or `0.5b` | trained on code |
| Reranking | `jina-reranker-v3.5` | best quality, long context |
| Reranking on a memory-tight host | `jina-reranker-v3` | lighter host-RAM profile on the `:cpu` image - see [Sizing](Sizing-And-Hardware#reranker-host-memory) |
| Cheap fast reranking, English only | `jina-reranker-v1-turbo-en` | 37.8M params, CPU OK |
| HTML to clean markdown (not the Jina Reader product) | `ReaderLM-v2` | 512K context, generation model served at `/v1/chat/completions` |
| Page image to Markdown (scans; render PDF pages to images first) | `jina-ocr-v1` | one page image in, Markdown out (tables as HTML, formulas as LaTeX); GPU only, served on vLLM |
| Closed decisions: routing, grading, yes/no, scores | `jina-decision-v1` | state + questions in, probability per option out; GPU only, served on vLLM |
| Legacy English embeddings | `jina-embeddings-v2-base-en` | Apache-2.0, no commercial license needed |

## Trade-offs

**Bigger isn't always better.** v5-text-small is a stronger model than v5-text-nano, but the nano is 3x smaller and runs on CPU. With a tight latency budget and English-only data, nano often wins.

**License model.** All catalog models are CC-BY-NC-4.0 except `jina-embeddings-v4` under the Qwen Research License and the Apache-2.0 models: the v2 text embeddings (`jina-embeddings-v2-base-*`), `jina-embedding-b-en-v1`, `jina-clip-v1`, `jina-colbert-v1-en` and the v1 rerankers. Commercial production use of the non-Apache models needs a license from Elastic. Any catalog model may be evaluated for non-commercial testing; for a deployment that must be Apache-2.0, use `jina-embeddings-v2-base-en` (or `-zh`, `-de`, `-es`). The License column of the [Model Catalog](Model-Catalog) is authoritative.

**Multimodal models cost more memory.** A v5.1-omni-small needs ~8GB VRAM. A v5-text-nano needs 2GB. If you are not indexing image, audio, video or PDF, do not pay for the capability.

**Matryoshka truncation lets you downsize an index.** The server accepts any `dimensions` value up to the model's full output and truncates to it; the Output column of the [Model Catalog](Model-Catalog) gives the smallest width each model was trained for. Index and query at the same truncated dimension, for example 128, to reduce storage and compute. Going below the smallest trained width is accepted but degrades quality.

## When to use multiple models

A real production stack often combines:

```mermaid
flowchart LR
    Q[User query] --> EMB[Embed query
v5-text-small]
    EMB --> VS[(Vector store
ES with v5-small index)]
    VS -->|top 100| RR[Rerank
reranker-v3.5]
    RR -->|top 10| APP[App]
```

- Embedding model for indexing and first-pass retrieval
- Reranker for high-precision top-K
- Optional ReaderLM if input is messy HTML, or `jina-ocr-v1` to turn scanned pages and PDF pages into Markdown before indexing

Both models can run side-by-side in two containers, OR you can deploy two replicas of each behind a load balancer if QPS demands it. See [Sizing & Hardware](Sizing-And-Hardware) for capacity planning.

## Next

- [Sizing & Hardware](Sizing-And-Hardware) - how much GPU/RAM/disk
- [Model Catalog](Model-Catalog) - full specs for every model
- [Deployment Patterns](Deployment-Patterns) - deployment examples by use case
