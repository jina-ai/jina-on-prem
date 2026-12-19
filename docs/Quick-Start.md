![quick start steps](images/quickstart-steps.svg)

Get your first `/v1/embeddings` response in five minutes.

We'll use a **prebuilt CPU image** of `jina-embeddings-v5-text-nano`. No GPU needed, no Python, no bundle phase. Pure Docker.

![quick-start](images/terminal-deploy.svg)

## The five-minute path

```mermaid
flowchart LR
    A[Pull image
from GHCR] --> B[Run container
docker run]
    B --> C[Health check
curl /health]
    C --> D[First embedding
curl /v1/embeddings]
```

## Prerequisites

- Docker installed (`docker ps` returns without error), plus `curl` and `jq` for the verification commands
- For GPU: an NVIDIA driver and the NVIDIA Container Toolkit (`nvidia-smi` works, and works inside a container); compare its CUDA version with the image's `ai.jina.cuda.version` label
- Free disk of 2-3x the image size, see [Sizing & Hardware -> Disk planning](Sizing-And-Hardware#disk-planning)
- Port 8080 available

No registry account and no token. Prebuilt images live in `ghcr.io/jina-ai/jina-on-prem/*` and pull anonymously.

> **Air-gapped target host?** Run steps 1-2 on a connected machine, transfer the `.tar.gz`, resume from step 3 on the offline host.
>
> **Two image names.** A manual `docker pull` creates `ghcr.io/jina-ai/jina-on-prem/<model>:<runtime>`. `docker load`, `bundle`, `pull-prebuilt.sh`, Compose and Kubernetes use the local name `jina/<model>:<runtime>`. Tag a manual pull before running it:
>
> ```bash
> docker tag ghcr.io/jina-ai/jina-on-prem/jina-embeddings-v5-text-nano:cpu \
>   jina/jina-embeddings-v5-text-nano:cpu
> ```

## 1. Pull the image

```bash
docker pull ghcr.io/jina-ai/jina-on-prem/jina-embeddings-v5-text-nano:cpu
```

For the download and on-disk size of each image, see [Sizing & Hardware -> Published image sizes](Sizing-And-Hardware#published-image-sizes).

> **arm64 hosts:** prebuilt images are `linux/amd64` only. On a non-GPU arm64 host use `--platform linux/amd64` on both `pull` and `run`; on an arm64 GPU host emulation cannot use the GPU, so build a native arm64 image instead. See [Troubleshooting](Troubleshooting#no-matching-manifest-on-arm64).

## 2. (Optional) Export for offline transport

If the target host has no network, tag the pulled image with its local name first, then save it:

```bash
docker tag ghcr.io/jina-ai/jina-on-prem/jina-embeddings-v5-text-nano:cpu \
  jina/jina-embeddings-v5-text-nano:cpu
docker save jina/jina-embeddings-v5-text-nano:cpu | gzip > jina-v5-nano.tar.gz
# Transfer jina-v5-nano.tar.gz to the air-gapped host (SCP, USB, ...), then on the host:
docker load < jina-v5-nano.tar.gz
```

The repo ships [`scripts/pull-prebuilt.sh`](https://github.com/jina-ai/jina-on-prem/blob/main/scripts/pull-prebuilt.sh) which does steps 1-2 in one command:

```bash
./scripts/pull-prebuilt.sh jina-embeddings-v5-text-nano cpu
```

## 3. Run

```bash
docker run -d --name jina-nano --restart unless-stopped -p 8080:8080 \
  jina/jina-embeddings-v5-text-nano:cpu
docker logs -f jina-nano   # watch for "Uvicorn running on http://0.0.0.0:8080"
```

For GPU: add `--gpus all` and use the `:gpu` tag. For `jina-ocr-v1` and `jina-decision-v1`, add `--shm-size=2g`; on Compose set `HEALTHCHECK_START_PERIOD=600s`, because those images can take minutes to load. On a non-GPU arm64 host add `--platform linux/amd64` to both `pull` and `run`.

## 4. Verify

```bash
curl http://localhost:8080/health
```
```json
{"status":"ok","model":"jina-embeddings-v5-text-nano","category":"text","device":"cpu","ready":true,"multimodal":false,"endpoint":"/v1/embeddings","schemas":["jina","openai","voyage","gemini","cohere"],"license":{"mode":"warn","valid":false,"reason":"no_license","fail_open":true}}
```

`"valid": false` with no key is the expected state: the default mode serves normally and only reports. See [Licensing](Licensing).

First embedding:

```bash
curl -s http://localhost:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input":["Hello world"]}' \
  | jq '.data[0].embedding | length'
# 768
```

If both calls succeed, you're live. The same container also speaks Cohere, Gemini, and Voyage protocols - see [API Reference](API-Reference) for examples.

## What you can do now

```mermaid
flowchart TB
    OK[Working /v1/embeddings] --> A[Wire into your app
OpenAI SDK with base_url=...]
    OK --> B[Hook up Elasticsearch
inference service]
    OK --> C[Try a bigger model
v5-text-small or v5.1-omni]
    OK --> D[Add a reranker
jina-reranker-v3.5]
    OK --> E[Bundle your own
Bundling Guide]
```

- [Deployment Patterns](Deployment-Patterns) - end-to-end deployment patterns
- [API Reference](API-Reference) - all five schemas, multimodal
- [Elasticsearch Integration](Elasticsearch-Integration) - inference endpoints, `semantic_text`, reranking, several replicas behind one URL
- [Picking a Model](Picking-A-Model) - decision tree for the other models, including document OCR
- [Bundling Guide](Bundling-Guide) - build your own bundle for models not in the prebuilt list
- [Cheat Sheet](Cheat-Sheet) - every command, endpoint and env var on one page

## When things go wrong

The errors that catch most first-time users:

- `permission denied while trying to connect to the docker API` -> you're not in the `docker` group. [Fix](Troubleshooting#docker-permission-denied).
- `Error response from daemon: error from registry: unauthorized` -> no image is published for that model and runtime. Check the Prebuilt column of the [Model Catalog](Model-Catalog).
- `bind: address already in use` -> something's on port 8080. Map a different port: `-p 9090:8080`.
- `no matching manifest for linux/arm64/v8` -> Apple Silicon Mac. Add `--platform linux/amd64` to `pull` and `run`. [Fix](Troubleshooting#no-matching-manifest-on-apple-silicon).

Full list: [Troubleshooting](Troubleshooting).
