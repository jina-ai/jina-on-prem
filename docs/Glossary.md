Short definitions for terms used across the wiki.

## A

**Air-gap**: a network configuration where the host cannot reach the public internet (or even an internal network outside its security perimeter). Common in banks, government, defense, hospitals.

**API schema**: the shape of a request/response. jina-on-prem exposes five simultaneously: Jina, OpenAI, Cohere, Google Gemini, Voyage AI. Each is a recognized industry contract, so existing apps usually work without code change.

## B

**Bundle**: the act of building a self-contained Docker image with weights, deps, and server code baked in. Also the resulting `.tar.gz`. Phase 1 of jina-on-prem.

## C

**ColBERT**: a "late interaction" retrieval model. Instead of one vector per document, it produces many per-token vectors and scores at query time. Higher quality, more storage. jina-on-prem supports `jina-colbert-v1-en` and `jina-colbert-v2`.

**CrossEncoder**: a model that takes a (query, document) pair and outputs a relevance score. The architecture pattern behind rerankers.

**CUDA**: NVIDIA's GPU programming platform. Used by the GPU images, which fall back to CPU on a host without one, except vLLM-served models such as `jina-ocr-v1` and `jina-decision-v1`, which need a GPU. The CUDA version an image carries, and so the driver it needs, is in its `ai.jina.cuda.version` label; see [Troubleshooting -> CUDA mismatch](Troubleshooting#cuda-mismatch).

## D

**Decision**: a model that answers closed questions (`choice`, `noul` yes/no, `score`) about a state with a probability per option and no generated text. jina-on-prem has `jina-decision-v1`, served on `/v1/decisions`.

**Deploy**: Phase 2. `docker load` + `docker run` on the offline machine. No network needed.

**Docker**: the container runtime jina-on-prem targets. Both bundle and deploy phases require Docker.

## E

**Embedding**: a fixed-size numerical vector that represents the meaning of a piece of text (or image, audio, video). Used for semantic search, clustering, classification.

**Elasticsearch inference service**: Elastic's plugin system for calling external models. jina-on-prem registers as `service: openai` (embeddings) or `service: cohere` (rerank).

**EOL (End of Life)**: for jina-on-prem, the point at which Jina/Elastic stops shipping fixes and standard support for a model generation. Unlike a hosted API, it does **not** stop your deployed model from running - the bundle keeps working indefinitely because you hold the weights. See [Product & Model Lifecycle](Product-And-Model-Lifecycle).

## F

**FastAPI**: the Python web framework powering the jina-on-prem server. Gives you `/docs` Swagger UI for free.

## G

**GHCR**: GitHub Container Registry (`ghcr.io`). Where prebuilt jina-on-prem images live. Published images pull anonymously; no account and no token.

## H

**HF Hub**: Hugging Face Model Hub. Where weights are downloaded from during Phase 1. Never called at runtime (`HF_HUB_OFFLINE=1` baked in).

## J

**Jina SM**: the name used in some commercial documents for jina-on-prem. See [Product & Model Lifecycle](Product-And-Model-Lifecycle).

## L

**L4**: NVIDIA's mid-range datacenter GPU (24 GB VRAM). A common, cost-effective default for jina-on-prem deployments.

## M

**Maintenance Term**: the window during which a model generation receives runtime security patches, dependency updates, bug fixes, and quantized builds. Covers the runtime and packaging, never the model's trained quality. See [Product & Model Lifecycle](Product-And-Model-Lifecycle).

**Matryoshka**: embeddings designed so any prefix is also a valid embedding. Index and query at the same truncated dimension, for example `dimensions: 128` on a 1024-dim model; going below the smallest trained width degrades quality. Named after Russian nesting dolls.

**Multimodal**: handles more than text. The v5.1 and v5 omni models accept text, image, audio, video and PDF; v4 accepts text and image; clip-v1/v2 accept text and image; `jina-reranker-m0` is a multimodal model in the catalog but is served text-only on this server; `jina-ocr-v1` takes a page image. Other models are text-only.

## O

**OCR**: optical character recognition, reading the text of a scanned or photographed page. jina-on-prem has `jina-ocr-v1`, which turns one page image into Markdown (tables as HTML, formulas as LaTeX). It is served on vLLM and is GPU only.

**Omni**: Jina's prefix for multimodal v5 and v5.1 models (`v5-omni-*`, `v5.1-omni-*`). Accept any combination of text, image, audio, video and PDF.

**OpenAI-compatible**: accepts requests in OpenAI's `/v1/embeddings` shape. Drop-in for any client using `openai.OpenAI(base_url=...)`.

## P

**Phase 1 / Phase 2**: Phase 1 = bundle (requires network), Phase 2 = deploy (offline). The two-phase model is the whole product.

**Prebuilt**: a jina-on-prem image already published to GHCR. Saves you from building yourself; `scripts/pull-prebuilt.sh` pulls one and writes it to a local `.tar.gz` for transfer. See the "Prebuilt" column in the README.

## R

**Reranker**: a model that takes a query + a list of candidate documents and returns relevance scores. Used after retrieval to improve top-K precision. jina-on-prem supports `jina-reranker-v3.5` and earlier versions.

**Runtime**: `cpu`, `gpu` or `gpu-opt`. `gpu-opt` is the `gpu` image with cross-request batching turned on, published for the embedding models; `bundle` builds `cpu` or `gpu`. Bundle once per runtime; deploy the appropriate one on the appropriate host.

## S

**SentenceTransformer**: the Python library used to load and run most embedding models. jina-on-prem uses it internally.

## T

**Task**: embedding optimization hint. v5 supports `retrieval.query`, `retrieval.passage`, `text-matching` (default), `classification`, `clustering`. Pass via the `task` field. Different tasks produce different embeddings for the same input.

**`.tar.gz`**: the gzipped Docker image. Output of `docker save | gzip`. The unit of transport for an air-gapped bundle.

## V

**v5.1 / v5 / v4 / v3 / v2 / v1**: model generations. v5.1 (2026) is the latest multimodal omni generation, superseding v5-omni; v5 text arrived in February 2026 and the v5 omni variants in May 2026. v3 (2024) is in maintenance; new deployments should prefer v5. v4 is Legacy. The v2 text embeddings, `jina-embedding-b-en-v1` and the v1 models are Apache-2.0.

**Voyage AI**: a vendor whose API jina-on-prem is compatible with. Both `/v1/embeddings` (with `input_type` / `output_dimension`) and `/v1/multimodalembeddings` work.

**vLLM**: an open-source inference engine for generative models. `jina-ocr-v1` and `jina-decision-v1` run on an in-process vLLM engine inside their images, behind the same API as every other model; you never run vLLM yourself.

**VRAM**: GPU memory. Each model has a recommended minimum; see [Model Catalog](Model-Catalog).
