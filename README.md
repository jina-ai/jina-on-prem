# jina-on-prem

On-prem deployment toolkit for Jina AI models. Bundle embedding, reranker, reader, document OCR and decision models into self-contained Docker images that run fully offline.

> **New here?** The [Quick Start wiki page](https://github.com/jina-ai/jina-on-prem/wiki/Quick-Start) gets you to your first `/v1/embeddings` response in 5 minutes using a prebuilt image. Full tutorials, troubleshooting, and the model catalog live in the [wiki](https://github.com/jina-ai/jina-on-prem/wiki).

![bundle flow](docs/images/bundle-flow.svg)

![demo](docs/images/terminal-deploy.svg)

```mermaid
flowchart TB
    subgraph Phase1["Phase 1: BUNDLE - requires network"]
        A["python jina-on-prem.py bundle"] --> B["Select model + runtime"]
        B --> C["Docker build, weights + deps baked in"]
        C --> D["docker save - .tar.gz"]
    end

    Phase1 -->|"USB / SCP / physical media"| Phase2

    subgraph Phase2["Phase 2: DEPLOY - no network needed"]
        E["docker load < model.tar.gz"] --> F["docker run -p 8080:8080"]
        F --> G["Multi-schema API ready: Jina / OpenAI / Gemini / Cohere / Voyage"]
        G --> H["Elasticsearch / Your App"]
    end
```

## Quick start

### Already have a prebuilt? Skip bundling

```bash
./scripts/pull-prebuilt.sh jina-embeddings-v5-text-nano cpu
# produces jina-embeddings-v5-text-nano-cpu.tar.gz
# transfer it, then on the offline machine:
docker load < jina-embeddings-v5-text-nano-cpu.tar.gz
docker run -p 8080:8080 jina/jina-embeddings-v5-text-nano:cpu
```

> **On a Mac (Apple Silicon)?** Prebuilt images are `linux/amd64` only, so a plain `docker pull` fails with `no matching manifest for linux/arm64/v8`. `pull-prebuilt.sh` handles this for you, falling back to `linux/amd64` only when the registry has nothing for your architecture; if you pull by hand, add the flag to both commands: `docker pull --platform linux/amd64 ...` and `docker run --platform linux/amd64 ...`. It then runs under Rosetta emulation, correct but slow - fine for a first look, not for a benchmark. To develop against the API on a Mac, skip Docker and run the server directly: `python jina-on-prem.py serve` uses native arm64 PyTorch.

### Bundle from scratch

```bash
python jina-on-prem.py list                                       # show all models
python jina-on-prem.py bundle                                     # interactive picker
python jina-on-prem.py bundle --model jina-embeddings-v5-text-nano --cpu-only --yes
```

### Deploy (air-gapped machine)

No repo, no scripts, no Python. Just Docker.

```bash
docker load < MODEL.tar.gz
docker run -p 8080:8080 jina/MODEL:cpu                           # CPU
docker run --gpus all -p 8080:8080 jina/MODEL:gpu                # GPU
curl http://localhost:8080/health
```

Or via docker compose:

```bash
MODEL=jina-embeddings-v5-text-nano RUNTIME=cpu docker compose up -d
# for embed + rerank side-by-side:
docker compose -f docker-compose.multi.yml up -d
```

### Python client

```bash
uv pip install openai requests
python examples/python_client.py
```

Drops in via OpenAI SDK with `base_url="http://your-host:8080/v1"`.

## Models

Supported: embeddings (v5.1, v5, v4, v3, v2), rerankers, readers, document OCR, decision, ColBERT, CLIP, VLM. Almost every model has a prebuilt image, and every model can be bundled from source. Headline picks:

| Model | Type | Modality | Params | VRAM | Prebuilt |
|---|---|---|---|---|---|
| `jina-embeddings-v5.1-omni-small` | embedding | multimodal | 2.13B | ~8GB | [cpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-embeddings-v5.1-omni-small) / [gpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-embeddings-v5.1-omni-small) |
| `jina-embeddings-v5.1-omni-nano` | embedding | multimodal | 1.22B | ~5GB | [cpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-embeddings-v5.1-omni-nano) / [gpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-embeddings-v5.1-omni-nano) |
| `jina-decision-v1` | decision | text | 25.2B | ~24GB | [gpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-decision-v1) only, see [Models served on vLLM](#models-served-on-vllm) |
| `jina-ocr-v1` | OCR | page image to Markdown | 3.4B | ~24GB | [gpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-ocr-v1) only, see [Models served on vLLM](#models-served-on-vllm) |
| `jina-reranker-v3.5` | reranker | text | 0.6B | ~3GB | [cpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-reranker-v3.5) / [gpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-reranker-v3.5) |
| `jina-embeddings-v5-omni-small` | embedding | multimodal | 1.74B | ~8GB | [cpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-embeddings-v5-omni-small) / [gpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-embeddings-v5-omni-small) |
| `jina-embeddings-v5-omni-nano` | embedding | multimodal | 1.04B | ~5GB | [cpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-embeddings-v5-omni-nano) / [gpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-embeddings-v5-omni-nano) |
| `jina-embeddings-v5-text-small` | embedding | text | 677M | ~3GB | [cpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-embeddings-v5-text-small) / [gpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-embeddings-v5-text-small) |
| `jina-embeddings-v5-text-nano` | embedding | text | 239M | ~2GB | [cpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-embeddings-v5-text-nano) / [gpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-embeddings-v5-text-nano) |
| `jina-reranker-v3` | reranker | text | 597M | ~3GB | [cpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-reranker-v3) / [gpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-reranker-v3) |
| `jina-clip-v2` | embedding | multimodal | 865M | ~4GB | [cpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-clip-v2) / [gpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-clip-v2) |
| `jina-embeddings-v3` | embedding | text | 570M | ~3GB | [cpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-embeddings-v3) / [gpu](https://github.com/orgs/jina-ai/packages/container/package/jina-on-prem%2Fjina-embeddings-v3) |

`jina-embeddings-v3` is in maintenance: existing deployments stay supported, and new deployments should prefer `jina-embeddings-v5-text-small` (see [Product & Model Lifecycle](https://github.com/jina-ai/jina-on-prem/wiki/Product-And-Model-Lifecycle#current-lifecycle-status)).

Full catalog with every model, VRAM, context windows, and licenses: [Model Catalog wiki](https://github.com/jina-ai/jina-on-prem/wiki/Model-Catalog) (auto-generated from [`models/catalog.json`](models/catalog.json)).

> CC-BY-NC-4.0 models require a commercial license for production use. Contact [Elastic sales](https://www.elastic.co/contact).

## Concurrent GPU serving (`:gpu-opt`)

The default `:gpu` server runs one forward pass at a time, so concurrent clients queue behind each other. The **`:gpu-opt`** tags add a server-side **dynamic batcher**: one GPU worker coalesces concurrent requests into length-sorted, token-budgeted batches, so clients can send one input at a time and still keep the GPU busy.

Published for the embedding models. Rerankers, ColBERT, reader and VLM models have `:cpu` and `:gpu` only, and the OCR and decision models `:gpu` only:

```bash
docker run --gpus all -p 8080:8080 \
  ghcr.io/jina-ai/jina-on-prem/jina-embeddings-v5-text-small:gpu-opt
```

Same weights, same API, same output as `:gpu`, verified per model, not assumed: the vectors are identical, or agree to cosine ≥ 0.9998, depending on the model; see [Sizing & Hardware](https://github.com/jina-ai/jina-on-prem/wiki/Sizing-And-Hardware#gpu-dynamic-batching-the-gpu-opt-images). Still **multi-task**: every task the model publishes (`retrieval.query`, `text-matching`, `classification` and the rest) behaves as it does on `:gpu`. **fp16** by default, matching the stock `:gpu` dtype.

Where the batcher earns its keep, and where it does not:

- **Many clients sending one or a few inputs each**: this is the case it exists for.
- **Few clients sending large `input` arrays**: no gain. The client is already batching, and `:gpu` is the simpler choice.

Whichever image you run, ask for `encoding_format: "base64"`: same numbers, and up to **2.6× the throughput** on bulk requests in [our measurement](https://github.com/jina-ai/jina-on-prem/wiki/Sizing-And-Hardware#ask-for-base64-embeddings), because a 768-dimension vector goes out as one string instead of 768 JSON floats. The OpenAI SDK does this by default. Tunable via `JINA_BATCH_TOKENS`, `JINA_BATCH_WAIT_MS` and `JINA_DTYPE`, with defaults baked in.

Which image for which traffic, the measured `:gpu` / `:gpu-opt` comparison, and image sizes: [Sizing & Hardware](https://github.com/jina-ai/jina-on-prem/wiki/Sizing-And-Hardware#gpu-dynamic-batching-the-gpu-opt-images).

## Models served on vLLM

Some models are served by an in-process [vLLM](https://github.com/vllm-project/vllm) engine rather than Transformers, because the engine's continuous batching and CUDA graphs are far faster for a token-by-token decoder or a marker-head classifier. Which ones: every catalog entry whose `runtime` starts with `vllm_`, such as `jina-ocr-v1` (OCR) and `jina-decision-v1` (decision). Same API, same `:gpu` tag, same license gate; what differs:

- **GPU only.** There is no `:cpu` image and `bundle --cpu-only` refuses. It needs 24 GB of GPU memory or more, such as an L4.
- **It claims the GPU.** vLLM pre-allocates most of the card's memory at startup. To share a GPU with another container, set `JINA_GPU_MEMORY_FRACTION` below the default on the model's catalog entry.
- **Startup takes a few minutes** while the engine compiles and captures CUDA graphs. The image's healthcheck allows for it; give your orchestrator's probes the same start period.
- **It needs shared memory.** The engine runs in a process it spawns and they talk over `/dev/shm`. Run with `--shm-size=2g` (compose: `shm_size: 2g`; Kubernetes: an `emptyDir` with `medium: Memory` mounted at `/dev/shm`).

The image is built on vLLM's own release image, not the distroless base the other images use: the engine's kernels are compiled at runtime and need a toolchain in the container. A scanner will report what every vLLM-based serving image carries; see the wiki's security page for what that means and what it does not.

The **OCR model** serves its chat route through vLLM's own OpenAI-compatible handler, so the request fields, `stream: true`, `finish_reason` values and error bodies are vLLM's. It takes one page per request as `image_url` (http or `data:`, bounded by `max_media_bytes` and `max_image_pixels` on the catalog entry) with the instruction as a text part beside it; asking for more output tokens than the model serves is refused with a 400 naming the field.

```bash
docker run --gpus all --shm-size=2g -p 8080:8080 \
  ghcr.io/jina-ai/jina-on-prem/jina-ocr-v1:gpu
curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,'$(base64 -w0 page.png)'"}}
  ]}]}'
```

`jina-ocr-v1` throughput per GPU and accuracy on olmOCR-Bench, the OCR benchmark its model card reports on, in line with the model card: [Sizing & Hardware](https://github.com/jina-ai/jina-on-prem/wiki/Sizing-And-Hardware#measured-on-olmocr-bench).

The **decision model** `jina-decision-v1` answers closed questions about a state on `POST /v1/decisions` (alias `POST /v1/systemone`), with a probability per option and no generated text. It ships the NVFP4 checkpoint (17.5 GB, 0.21 points below BF16 on the Decision Index) so one L4 fits it, and serves 32K tokens per question (the model's 256K native context is capped to the hosted API's 32K per-question limit to fit the card). Requests hold 1 to 128 questions; `choice` takes 2 to 255 options, `noul` is yes/no, and `score` takes 2 to 10 ordered levels. The response shape and scoring follow the hosted API; see [API Reference](https://github.com/jina-ai/jina-on-prem/wiki/API-Reference#decision-models-jina-decision-v1).

```bash
docker run --gpus all --shm-size=2g -p 8080:8080 \
  ghcr.io/jina-ai/jina-on-prem/jina-decision-v1:gpu
curl http://localhost:8080/v1/decisions -H 'Content-Type: application/json' -d '{
  "state": "Build failed after the API key rotation. Customers cannot publish.",
  "questions": {
    "team": {"type": "choice", "instructions": "Which team should take this?",
             "criteria": {"billing": "Charges and refunds", "support": "Technical failures"}},
    "blocked": {"type": "noul", "instructions": "Is the customer blocked right now?"}
  }
}'
```

## API at a glance

The server speaks five provider schemas on the same port simultaneously, plus Jina's decision contract:

```bash
# Jina / OpenAI / Voyage AI
curl http://localhost:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input": ["Hello world"]}'

# Cohere
curl http://localhost:8080/v2/embed \
  -H 'Content-Type: application/json' \
  -d '{"texts": ["hi"], "input_type": "search_query"}'

# Google Gemini
curl 'http://localhost:8080/v1/models/MODEL:embedContent' \
  -H 'Content-Type: application/json' \
  -d '{"content": {"parts": [{"text": "hi"}]}, "taskType": "RETRIEVAL_QUERY"}'

# Reranker
curl http://localhost:8080/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{"query": "best embedding model", "documents": ["..."], "top_n": 2}'

# Reader / VLM models generate text instead of vectors; for OCR, send a page image (see Models served on vLLM above)
curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "hi"}]}'

# Decision model: closed questions about one state, probabilities out
curl http://localhost:8080/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{"state": "Build failed after the API key rotation.", "questions": {"blocked": {"type": "noul", "instructions": "Is the customer blocked?"}}}'
```

Tasks (`retrieval`, `text-matching`, `classification`, ...), matryoshka truncation (`dimensions: 128`), and multimodal inputs (omni / clip / v4 / vlm models): see the [API Reference wiki](https://github.com/jina-ai/jina-on-prem/wiki/API-Reference).

Elasticsearch inference service drop-in: [Elasticsearch integration](https://github.com/jina-ai/jina-on-prem/wiki/Elasticsearch-Integration).

## Licensing (time-sensitive keys)

Optional offline entitlement signal: a signed, expiring key that records a visible "expires on X" date against a deployment. Fully air-gapped (local HMAC check, no phone-home); issuing/renewing needs **no image rebuild** (key injected at run time). Enterprise customers receive a key from Elastic, tied to their purchase. Anyone can also mint one with the CLI, for example for a trial or for internal tracking:

```bash
python jina-on-prem.py keygen --sub acme-corp --days 90        # self-mint a 90-day key
docker run -e JINA_LICENSE_KEY=JINA-xxx.yyy -p 8080:8080 jina/MODEL:cpu   # a key from Elastic or from keygen
curl -s http://localhost:8080/health   # shows license status; every GET, /health and the docs pages always pass
```

**Fail-open by default: a running deployment is never blocked.** The default `warn` mode always serves - a missing/expired/invalid key only logs and shows in `/health`. Hard 403 blocking is opt-in via `JINA_LICENSE_MODE=enforce` (trials/POCs only), and even then an expired key survives a grace window. Compliance speed-bump, not DRM - the signing secret ships in the image, so this is an honest-system check rather than a lock. Details: [Licensing wiki](https://github.com/jina-ai/jina-on-prem/wiki/Licensing).

## Architecture

**Two-phase model**: bundle (Phase 1, connected) and deploy (Phase 2, offline). Same terminology as zarf, NVIDIA NIM, and Red Hat disconnected install.

- **Zero-dep CLI**: `jina-on-prem.py` uses Python stdlib only
- **Weights baked in**: multi-stage Docker build downloads weights at bundle time; `HF_HUB_OFFLINE=1` + `TRANSFORMERS_OFFLINE=1` enforced at runtime
- **No connection of its own**: the server opens nothing outbound on its own initiative. It will fetch an `http(s)` image or video URL when a *request* contains one - reachability is your network's decision, and `--network none` still serves every model. Only `http`/`https` and inline `data:` URLs are read, capped at 10 MB with an 8s budget, unless the model's catalog entry sets its own size cap (the OCR model allows a scanned page)
- **Wolfi images**: `Dockerfile.gpu` (CUDA from the PyTorch wheels, FP16) and `Dockerfile.cpu`. The prebuilt images are distroless, with no shell or package manager, and run as a non-root user. Models served on vLLM are the exception: `Dockerfile.vllm`, on vLLM's own release image (see above)
- **Per-model pinned deps**: `catalog.json` `deps` field drives exact versions per model; a vLLM-served model takes vLLM's pins from its Dockerfile instead
- **Multi-schema API**: Jina, OpenAI, Voyage AI, Cohere, Gemini - all active simultaneously
- **GPU auto-detect**: falls back to CPU if no CUDA available (not for a vLLM-served model, which needs a GPU)
- **Matryoshka**: pass `dimensions` to truncate embeddings to any supported size

### Serve without Docker

If model dependencies are already installed:

```bash
python jina-on-prem.py serve --model jinaai/jina-embeddings-v5-text-nano --port 8080
python jina-on-prem.py serve --local-path /data/models/jina-v5-nano
```

## Repo structure

```
jina-on-prem/
- jina-on-prem.py             # CLI: list / bundle / deploy / serve / keygen
- models/
  - catalog.json           # model registry with pinned deps
- docker/
  - Dockerfile.gpu         # GPU image (Wolfi, CUDA from PyTorch wheels, FP16)
  - Dockerfile.cpu         # CPU image (Wolfi)
  - Dockerfile.vllm        # GPU image for models served on vLLM (vLLM's release image)
  - download_model.py      # Model download + patch script (build stage)
  - download_vllm_model.py # the same for a vLLM-served model
  - vllm-plugin/           # registers the model's architecture with vLLM
  - verify_staging.py      # build gate: remote-code files staged before runtime
- server/
  - app.py                 # FastAPI app: mounts the adapters, license gate, /health
  - adapters/              # one module per API schema: Jina, OpenAI, Voyage, Cohere, Gemini, decisions
  - families/              # one class per model runtime: embedding, reranking, generation, decision
  - ...                    # engine, batching, tasks, license, throughput stats and helpers
  - requirements.txt       # deps for `serve` mode; images pin theirs in the Dockerfiles
- k8s/
  - jina-on-prem.yaml      # Kubernetes Deployment, Service, HPA, optional Ingress
- examples/
  - python_client.py       # minimal client for the common request patterns
- scripts/
  - bootstrap-gcp.sh       # provisions a Google Cloud VM for bundling
  - pull-prebuilt.sh       # pull GHCR image + save tar.gz for offline transport
  - benchmark.py           # throughput benchmark
- docker-compose.yml          # one model
- docker-compose.multi.yml    # embedding + reranker
- docker-compose.replicas.yml # replicas of one model behind nginx
- nginx-replicas.conf         # nginx config for the replicas file
- verify-offline.sh          # prove an image serves with no network at all
```

## Documentation

- [Quick Start](https://github.com/jina-ai/jina-on-prem/wiki/Quick-Start) - 5-minute walkthrough with a prebuilt image
- [Bundling Guide](https://github.com/jina-ai/jina-on-prem/wiki/Bundling-Guide) - build your own from a connected machine
- [Model Catalog](https://github.com/jina-ai/jina-on-prem/wiki/Model-Catalog) - every model with full metadata
- [API Reference](https://github.com/jina-ai/jina-on-prem/wiki/API-Reference) - five schemas, multimodal inputs, tasks, ES integration
- [Elasticsearch Integration](https://github.com/jina-ai/jina-on-prem/wiki/Elasticsearch-Integration) - inference endpoints for embeddings and rerank
- [Sizing & Hardware](https://github.com/jina-ai/jina-on-prem/wiki/Sizing-And-Hardware) - capacity planning and published image sizes
- [Licensing](https://github.com/jina-ai/jina-on-prem/wiki/Licensing) - the optional offline license key, its modes and `/health` fields
- [Troubleshooting](https://github.com/jina-ai/jina-on-prem/wiki/Troubleshooting) - common errors and the fixes that work
- [Product & Model Lifecycle (EOL)](https://github.com/jina-ai/jina-on-prem/wiki/Product-And-Model-Lifecycle) - how long a deployed model is supported, and why models are maintained differently from software
- [Security & Hardening](https://github.com/jina-ai/jina-on-prem/wiki/Security-And-Hardening) - network behaviour, authentication, and a hardening checklist
- [Support](https://github.com/jina-ai/jina-on-prem/wiki/Support) - where to report a problem, and what not to put in a public tracker
