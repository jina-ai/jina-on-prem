Capacity planning for jina-on-prem deployments. Covers GPU vs CPU choice, VRAM by model, expected throughput, disk, and redundancy.

## The three knobs

```mermaid
flowchart LR
    A[Pick a model] --> B[Pick a runtime]
    B --> C[Size the host]
    C --> D[Estimate throughput]
    D -.- E[If under, add replicas
or move to bigger GPU]
```

## Runtime: GPU or CPU?

| | CPU image (`:cpu` tag) | GPU image (`:gpu` tag) |
|---|---|---|
| Base | Wolfi, see [Bundling Guide -> Base image](Bundling-Guide#base-image) | Wolfi, with CUDA 12.6 from the PyTorch wheels |
| Image size | under 2 GB for the v5 text models and the v3 / v3.5 rerankers; see [Published image sizes](#published-image-sizes) | the CPU image plus a few GB of CUDA runtime; 4-6 GB for the same models |
| Needs GPU on host | no | for GPU inference, with an NVIDIA driver that supports the image's CUDA (see [Troubleshooting -> CUDA mismatch](Troubleshooting#cuda-mismatch)); without one it falls back to CPU (not the vLLM-served `jina-ocr-v1` and `jina-decision-v1`, which need a GPU) |
| Latency, single request (rough estimate) | 200-2000 ms | 10-200 ms |
| Throughput, batched (rough estimate) | ~5-20 docs/s | 100-1000 docs/s |

The latency and throughput rows are rough estimates that vary with model, input length and hardware; measure on your own.

As a rough guide, under 10 QPS sustained CPU is fine and cheaper; above 10 QPS or for interactive latency use a GPU. Measure on your own workload.

## Supported platforms

| Platform | Status |
|---|---|
| Linux x86_64 with Docker 24+ | Supported; all prebuilt images are `linux/amd64` |
| CPU images | Any x86_64 Linux host |
| NVIDIA L4, A10G, A100, H100 | Supported by every GPU image, subject to the image's CUDA label and driver; OCR throughput on H100 has not been measured on-prem |
| NVIDIA RTX PRO 6000 (Blackwell) | Supported by the vLLM-served `jina-ocr-v1` and `jina-decision-v1` images; a Transformers GPU image ships PyTorch's CUDA 12.6 wheels, which have no Blackwell kernels, and needs a cu128 build that is not tested |
| NVIDIA DGX Spark / GB10, Grace, other ARM64 GPU hosts | Not supported by prebuilt images; there is no supported native arm64 GPU build path today |
| Docker Compose, Kubernetes | Supported; sample manifests in the repo; Kubernetes needs the NVIDIA device plugin |
| Podman / OpenShift | The image is a normal OCI image; rootless Podman needs CDI (`--device nvidia.com/gpu=all`) instead of Docker's `--gpus all`, and OpenShift needs an SCC that permits UID 65532 and writable `/tmp`; commands in [Deployment Patterns -> Internal registry, Podman and systemd](Deployment-Patterns#internal-registry-podman-and-systemd) |
| Offline registry | Tag and push the loaded `jina/<model>:<runtime>` image to your internal registry with `skopeo copy docker-daemon:... docker://...` or `docker push`; full transfer sequence in [Deployment Patterns -> Internal registry, Podman and systemd](Deployment-Patterns#internal-registry-podman-and-systemd) |

Prebuilt GPU images carry PyTorch's CUDA 12.6 wheels. The vLLM images carry their own CUDA version in the same `ai.jina.cuda.version` label: read it from the image you pulled (the published `jina-ocr-v1:gpu` reports 12.9, `jina-decision-v1:gpu` and an image bundled from this repo report 13.2). A driver older than the label falls back to CPU on Transformers images, while the vLLM images fail because they have no CPU path. For drivers that support CUDA 11.8 but not 12.6, the four v5 embedding models (`jina-embeddings-v5-text-small`, `jina-embeddings-v5-text-nano`, `jina-embeddings-v5-omni-small`, `jina-embeddings-v5-omni-nano`) also publish `:gpu-cu118` tags carrying CUDA 11.8 in the `ai.jina.cuda.version` label.

## Per-model VRAM and recommended GPU

| Model | Min VRAM | Recommended GPU | Notes |
|---|---|---|---|
| jina-embeddings-v5.1-omni-small | 8 GB | L4 / A10G / A100 | multimodal |
| jina-embeddings-v5.1-omni-nano | 5 GB | T4 / L4 | multimodal |
| jina-decision-v1 | 24 GB | L4 (minimum); larger cards for concurrency | GPU only; see [Decision model](#decision-model-jina-decision-v1) |
| jina-ocr-v1 | 24 GB | L4 (minimum); A100 / RTX PRO 6000 for volume; H100 not yet measured | GPU only; see [Document OCR](#document-ocr-jina-ocr-v1) |
| jina-reranker-v3.5 | 3 GB | L4 | 128K context |
| jina-embeddings-v5-omni-small | 8 GB | L4 / A10G / A100 | multimodal |
| jina-embeddings-v5-omni-nano | 5 GB | T4 / L4 | multimodal |
| jina-embeddings-v5-text-small | 3 GB | L4 / A10G | T4 OK with smaller batches |
| jina-embeddings-v5-text-nano | 2 GB | T4 / L4 | CPU also fine |
| jina-reranker-v3 | 3 GB | L4 | 128K context |
| jina-code-embeddings-1.5b | 4 GB | L4 | |
| jina-embeddings-v4 | 10 GB | A10G / A100 | multimodal, 32K |
| ReaderLM-v2 | 4 GB | L4 | 512K context, plan for bigger batches |
| jina-clip-v2 | 4 GB | L4 | text + image |

Min VRAM is what the model itself needs; any GPU with at least that much runs it. Recommended GPU is a common, cost-effective card, not a minimum. Full per-model VRAM in the [Model Catalog](Model-Catalog).

An L4 (24 GB) is a cost-effective default. Every model in the catalog fits on one, `jina-embeddings-v4` included, and 24 GB is the minimum `jina-ocr-v1` and `jina-decision-v1` are tested on. An A10G or an A100 works as well where your cloud offers those instead; pick an A100 when you need lower latency.

`vram_gb` is GPU memory; a `:cpu` image keeps the weights in host RAM and a request's peak grows with its tokens, so size host RAM from model size plus request length and measure on your workload. The measured CPU numbers for listwise rerankers are in [Reranker host memory](#reranker-host-memory).

## Document OCR (`jina-ocr-v1`)

The OCR model is served on an in-process vLLM engine, which sizes differently from the other models:

- **GPU only, 24 GB or more.** An L4 is the smallest card it runs on; larger cards are faster (table below). There is no `:cpu` image.
- **It takes most of the card.** vLLM pre-allocates a fixed share of GPU memory at startup (the `gpu_memory_utilization` on the model's catalog entry) and uses it for concurrent requests. To put a second container on the same GPU, lower it with `JINA_GPU_MEMORY_FRACTION`.
- **Cold start is minutes.** The engine compiles and captures CUDA graphs before `/health` reports ready. Size your orchestrator's start-up probes for it.
- **It needs shared memory.** Run with `--shm-size=2g`; all shipped compose files and the Kubernetes manifest set it.

### Measured on olmOCR-Bench

Throughput and accuracy are measured on [olmOCR-Bench](https://huggingface.co/datasets/allenai/olmOCR-bench), the public benchmark the [model card](https://huggingface.co/jinaai/jina-ocr-v1) reports on, with all 1,403 pages, 32 requests in flight and the model card's benchmark instruction. Each page is rendered at 1288 pixels on its longest side and scored with the benchmark's scorer against the published `:gpu` image. The on-prem image uses the standard decoding path, not the model card's FastMTP draft-head path; this affects page rate, not the output format.

| GPU | Pages per second | olmOCR-Bench overall |
|---|---|---|
| L4 | 0.68 | 82.5 |
| RTX PRO 6000 | 3.45 | 82.2 |
| A100, from the model card | 2.57 | 83.4 |

The on-prem image writes about 1,075 output tokens per page against the model card's 1,085, and its overall score is within about one point of the model card's reported score. Speeds differ because the model card's A100 figure includes FastMTP; compare page rates with that difference in mind. H100 throughput is not yet measured on the on-prem image; derive it by running the benchmark on an H100 before planning capacity.

A page is generated token by token, so time per page follows the length of the page's text, not the size of the image. Concurrent requests share the GPU through continuous batching, so throughput rises with concurrency while each page takes longer. The image is among the largest in the catalog, because it carries vLLM's own CUDA stack.

## Decision model (`jina-decision-v1`)

The decision model is served on an in-process vLLM engine from the NVFP4 checkpoint (17.5 GB, 0.21 points below BF16 on the Decision Index), which is what lets a 24 GB card run it:

- **GPU only, 24 GB or more.** An L4 is the smallest card it runs on; there is no `:cpu` image. Larger cards or a higher `max_num_seqs` serve more questions concurrently.
- **32K tokens per question.** The model's native context is 256K, but on a 24 GB card the 17.5 GB checkpoint leaves too little room for a 256K KV cache; the image caps each question's rendered prompt at 32K, the same per-question limit as the hosted API.
- **1 to 128 questions per request.** Each question is scored on its own prompt; questions about the same state share the request and the engine batch.
- **It claims the GPU.** vLLM pre-allocates most of the card at startup; lower `JINA_GPU_MEMORY_FRACTION` to share the GPU with another container.
- **Cold start is minutes.** The image loads a 17.5 GB NVFP4 checkpoint and runs vLLM eager, with no torch.compile or CUDA graphs, before `/health` reports ready. Size orchestrator probes for it.
- **It needs shared memory.** Run with `--shm-size=2g`; all shipped compose files and the Kubernetes manifest set it.
- **Probabilities drift slightly between calls.** The NVFP4 checkpoint is W4A4 and vLLM's default kernels sum in batch-dependent order, so repeated identical requests are not bit-identical: the hosted stack measured a median change of 0.03, more than 0.1 in 14% of pairs, up to 0.40, and cross-boot flips of 2.5% choice, 2.0% noul and 5.8% score (0.4%, 0.7% and 0% on fp16). Prefer `choice` over `noul`; vLLM batch-invariant mode is bit-identical but adds 36-52% median latency at low concurrency and is not enabled.

On one L4, warmed and one request at a time, the three-question example in the [API Reference](API-Reference#decision-model-jina-decision-v1) returns in 0.8 s, and a 255-option choice plus a 10-level score returns in 2.2 s. The engine runs eager to fit the 24 GB card.

## Reranker host memory

The listwise rerankers (`jina-reranker-v3`, `jina-reranker-v3.5`) score a block of documents in one forward pass instead of one document at a time, so the memory a single request needs grows with the **square** of the tokens in that request, not linearly with the document count. Size the host from the largest request you intend to send, not from the average.

On GPU this is not a practical constraint at L4 size: one request of 16 documents of mixed length, about 29K tokens in total with the longest document at 90,000 characters, completes in 8.4 s using 8.7 GB of the L4's usable 23 GB.

On the `:cpu` image, host RAM is the binding constraint. Measured with `jina-reranker-v3.5:cpu` on an 8 vCPU, 31 GB RAM host, uniform 2000-character English documents, one request at a time:

| Documents per request | Total characters | Result |
|---|---|---|
| 8 | 16,000 | 34 s |
| 12 | 24,000 | 67 s |
| 16 | 32,000 | 108 s |
| 24 | 48,000 | exceeds 31 GB; the host OOM-kills the container (exit 137) |

Two ways to stay inside a RAM budget: cap documents per request at the client and page through the candidate list, or give the host more RAM. On the same 31 GB host, `jina-reranker-v3:cpu` completed the mixed-length request above, which `jina-reranker-v3.5:cpu` could not, so it is the safer pick where RAM is fixed and small.

These are the model's own batching defaults, not a jina-on-prem setting - there is no knob in the container to change them.

## Disk planning

```mermaid
flowchart LR
    A[Connected builder
100 GB or more] --> B[.tar.gz
under 20 GB per model]
    B --> C[Air-gapped host
20-100 GB depending on
how many models]
```

- **Builder machine**: sized in [Bundling Guide -> Prerequisites](Bundling-Guide#prerequisites-connected-machine). Each build holds the built image (expanded, so larger than the compressed sizes below), its tar.gz, and the Docker BuildKit cache (up to 20 GB), which is why the builder needs far more disk than the target.
- **Target host**: plan 2-3x the compressed bundle size in free disk for the loaded image and Docker layers. For a 4 GB image, plan 10 GB.
- **Reclaim**: `docker builder prune -af` between bundles. `docker system prune -f` after.

### Published image sizes

Compressed size is what you download, and close to what `docker save | gzip` produces for offline transport. On disk after `docker pull` or `docker load` it expands, so size the target host off `docker images`, not off these figures.

Exact sizes change with every release, because the base image and the wheels do, so plan from the bands below. For the exact size of the build you are about to transport, pull it and read `docker images`, or run `scripts/pull-prebuilt.sh` and check the `.tar.gz` it writes.

| | `:cpu` | `:gpu` |
|---|---|---|
| `jina-embeddings-v5-text-*`, `jina-reranker-v3`, `jina-reranker-v3.5` | under 2 GB | 4-6 GB |
| Other embeddings, rerankers, ColBERT, readers, `jina-clip-v1` | under 7 GB | under 10 GB |
| `jina-clip-v2`, `ReaderLM-v2` | roughly 15 GB | roughly 18 GB |
| `jina-ocr-v1` | - | 17.37 GB |
| `jina-decision-v1` | - | 26.80 GB |

`:gpu-opt` is the `:gpu` image with the batcher enabled, byte for byte the same size.

A GPU image is the CPU image plus the CUDA runtime, a fixed few GB on every one, so picking a smaller model saves far less on GPU than on CPU. `jina-clip-v2` and `ReaderLM-v2` are the outliers on both runtimes because their Hugging Face repositories include large ONNX exports that the downloader bakes in; the PyTorch weights themselves are much smaller. `jina-ocr-v1` and `jina-decision-v1` have `:gpu` images only and are larger again (17.37 GB and 26.80 GB compressed layers on the published tags), because they carry vLLM's own CUDA stack and the decision checkpoint is 17.5 GB.

## Ask for `base64` embeddings

Before any hardware decision, check how your client asks for its vectors. A 768-dimension embedding comes back either as 768 JSON numbers or as one base64 string, and at 128 inputs per request that is 98,304 floats to render into text. On bulk requests the rendering costs more than the inference.

Same server, same image, same GPU, same inputs; only the requested `encoding_format`:

| shape (concurrency x inputs) | float tok/s | base64 tok/s | ratio |
|---|---|---|---|
| 1 x 1 | 603 | 616 | 1.02 |
| 8 x 1 | 2,152 | 2,128 | 0.99 |
| 32 x 1 | 4,657 | 5,834 | 1.25 |
| 64 x 1 | 4,266 | 5,265 | 1.23 |
| 8 x 32 | 11,649 | **27,536** | **2.36** |
| 4 x 128 | 12,358 | **32,118** | **2.60** |

`jina-embeddings-v5-text-nano` on one L4, 4 rounds per cell, end to end over HTTP. The first two rows are inside run-to-run noise; the bulk rows are the result.

The GPU did identical work in both columns: batch rows per forward pass were unchanged, so the entire difference is serialisation. The vectors are the same numbers: decode the base64 back to float32 and it matches the float response element for element, not approximately.

The OpenAI SDK sends no `encoding_format` unless you pass `encoding_format="base64"`, and the server then returns float. SDK and raw HTTP clients both have to ask:

```bash
curl -s http://localhost:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input": ["..."], "encoding_format": "base64"}'
```

## Throughput math

Rough throughput on a single L4, batch size 32, measured through `SentenceTransformer.encode()` rather than over HTTP, so it excludes the serialisation cost above and reads high against a float-encoded API call:

| Model | Tokens/s | Documents/s (avg 50 tokens) |
|---|---|---|
| v5-text-nano | ~30,000 | ~600 |
| v5-text-small | ~12,000 | ~240 |
| v5-omni-small (text only) | ~6,000 | ~120 |

(Starting estimates from `scripts/benchmark.py`. Measure on your own hardware.)

The listwise rerankers are not covered by `scripts/benchmark.py` - it drives `SentenceTransformer.encode()`, and they are not SentenceTransformer models. Measured instead through `POST /v1/rerank` on the `:gpu` images, one L4, batch of 32 documents per request, warmed, median of a 30 s steady-state run:

| Model | 50-token documents | 500-token documents |
|---|---|---|
| reranker-v3.5 | 193 doc-query pairs/s | 12 doc-query pairs/s |
| reranker-v3 | 229 doc-query pairs/s | 21 doc-query pairs/s |

Reranker throughput falls off sharply with document length because the whole batch goes through one forward pass. Budget by total tokens per request, not by document count.

For higher throughput:
1. **Ask for `base64`**, as above. Free, and the largest single factor on bulk requests.
2. **Batch at the client.** Send 32-256 inputs per request, not one at a time.
3. **Use matryoshka** to truncate output dims at query time if the index dim doesn't need to be full size.
4. **Multiple replicas.** A 4-vCPU + 1xL4 host can run one container. Two hosts -> 2x. Load balance with anything (nginx, HAProxy, ALB); [Elasticsearch Integration](Elasticsearch-Integration#more-than-one-replica) has a ready compose file with nginx in front.
5. **Bigger GPU.** Measure the gain on your own traffic before sizing for it.

## GPU dynamic batching: the `:gpu-opt` images

![GPU dynamic batching](images/gpu-dynamic-batching-v2.svg)

A `:gpu` container runs one forward pass at a time, so if your clients each send one input and there are many of them, they queue. The `:gpu-opt` tag is the same image with a server-side batcher enabled: one GPU worker collects whatever requests are in flight, sorts them by length, packs them into a token-budgeted batch and runs them together. Published for every embedding model; rerankers, ColBERT and reader images come as `:cpu` and `:gpu` only, and `jina-ocr-v1` and `jina-decision-v1` as `:gpu` only.

**Which one to run**, from measuring both on the same GPU across every embedding model:

| Your traffic | Choose | Why |
|---|---|---|
| Many clients, one or a few inputs per request | `:gpu-opt` | The batcher does the batching your clients are not doing. Latency improves too, because a request waits behind a batch instead of behind a queue. |
| Few clients, 32-256 inputs per request | `:gpu` | No gain to collect: the client already batches. Across the embedding models the median difference at these shapes was 0.98x at 8x32 and 0.93x at 4x128, and the worst case was 0.58x. |
| Mixed, or you are not sure | `:gpu-opt` | It is never much worse on bulk traffic and much better on concurrent traffic. Check against your own shape. |

Gains on concurrent single-input traffic are large; measure them on your own traffic shape.

The two images return the same vectors. Same corpus, same GPU, one image after the other:

| Model | min cosine | max per-dimension delta |
|---|---|---|
| `jina-embeddings-v5.1-omni-small`, `jina-embeddings-v5.1-omni-nano` | 1.0 | 0 |
| `jina-embeddings-v5-text-nano`, `-text-small`, `-omni-nano`, `-omni-small` | 1.0 | 0 |
| `jina-embeddings-v3`, `jina-embeddings-v4`, `jina-clip-v1`, `jina-clip-v2` | 1.0 | 0 |
| `jina-embeddings-v2-base-en` | 0.99999983 | 7.3e-05 |
| `jina-embeddings-v2-base-es` | 0.99999981 | 7.1e-05 |
| `jina-embeddings-v2-base-code` | 0.99999976 | 8.8e-05 |
| `jina-embedding-b-en-v1` | 0.99999919 | 1.9e-04 |
| `jina-embeddings-v2-base-de` | 0.99999907 | 2.4e-04 |
| `jina-code-embeddings-0.5b` | 0.99999749 | 4.4e-04 |
| `jina-code-embeddings-1.5b` | 0.99999738 | 7.4e-04 |
| `jina-embeddings-v2-base-zh` | 0.99989038 | 1.6e-03 |

Half are identical to the last bit. The rest differ only where a different batch composition changes floating-point summation order, which is normal for any batching inference server and is far below the scale that affects retrieval ranking.

To check this on your own hardware, embed the same inputs against both images and compare. No special tooling is needed, since both accept the identical request.

Tuning, if the defaults do not fit: `JINA_BATCH_TOKENS` (token budget per batch), `JINA_BATCH_WAIT_MS` (how long the worker waits for more requests before running), `JINA_DTYPE`. By default the token budget is measured from the GPU at startup. `-e JINA_BATCH=1` turns the same batcher on in a plain `:gpu` embedding image; `JINA_BATCH_TOKENS` and `JINA_BATCH_WAIT_MS` only apply while batching is on.

## Deployment topologies

![Deployment topologies](images/deployment-topologies-v3.svg)

Three common placements:

- **Sidecar to the app**: jina-on-prem and the calling app on the same VM/pod. Lowest latency (localhost). Best when the app needs many embedding calls per request.
- **Shared service**: one jina-on-prem host serving multiple apps via internal DNS. Easier to right-size; one place to patch.
- **Behind Elasticsearch**: ES inference service calls jina-on-prem at indexing and query time. Apps talk only to ES. Cleanest for search-only stacks.

`docker run` and Compose use `--restart unless-stopped`; on a systemd-managed host, wrap the same `docker run` in a unit or keep that policy (see [Deployment Patterns -> Internal registry, Podman and systemd](Deployment-Patterns#internal-registry-podman-and-systemd)). There is no separate jina-on-prem service process to install.

## Redundancy

The placement and redundancy patterns in [Deployment topologies](#deployment-topologies) cover this section.

- **Single host** is fine for POC, dev, internal tools. No redundancy.
- **Active-active** with two hosts behind any layer-4 (TCP) load balancer. Models are stateless so any request can go to any replica. Use this for production. Maintain spare image tarballs on disk so you can rebuild a host without rebundling.
- **Kubernetes** if you already run it. Each pod is `docker run` with a `Service` and `Deployment`. Persistent volume not needed (model is in the image). NodeSelector for GPU nodes if you mix GPU and CPU.

A ready-to-apply manifest with Namespace + Deployment + Service + HPA + Ingress lives at [`k8s/jina-on-prem.yaml`](https://github.com/jina-ai/jina-on-prem/blob/main/k8s/jina-on-prem.yaml):

```bash
# Load the image on every node (no internal registry needed).
# Nodes running containerd (most current Kubernetes) import into its k8s.io namespace;
# on a node that runs Docker as its runtime, use "docker load" instead.
for n in node-1 node-2 node-3; do
  docker save jina/jina-embeddings-v5-text-small:gpu | ssh $n "sudo ctr -n k8s.io images import -"
done

# Edit the nodeSelector to match your GPU nodes (the sample has GKE's NVIDIA-L4 label).
# For a CPU image, remove the nodeSelector and the nvidia.com/gpu limit.
# The HPA needs metrics-server; comment out the Ingress unless nginx-ingress is installed.
kubectl apply -f k8s/jina-on-prem.yaml
kubectl -n jina-on-prem rollout status deployment/jina-embed
kubectl -n jina-on-prem port-forward svc/jina-embed 8080:8080
curl http://localhost:8080/health
```

The manifest includes:

- `Deployment` with 2 replicas, rolling update strategy, GPU `nodeSelector`
- `Service` (ClusterIP) on port 8080
- `HorizontalPodAutoscaler` that scales 2-8 pods based on CPU
- `Ingress` example for nginx-ingress (comment out if not using)
- Container `securityContext` (non-root, read-only root filesystem, no privilege escalation, all capabilities dropped)
- Startup, readiness and liveness probes, with a `/tmp` emptyDir for the read-only root

To run two models (embed + rerank), copy the Deployment+Service blocks with different names and images.

## Prerequisites checklist

Before deploying or transferring a bundle:

- [ ] Host with Docker 24+ installed
- [ ] (GPU) `nvidia-smi`'s CUDA Version at or above the image's `ai.jina.cuda.version` label (see [Troubleshooting -> CUDA mismatch](Troubleshooting#cuda-mismatch)), CUDA Container Toolkit installed (`nvidia-smi` works in container)
- [ ] Disk: 2-3x the bundle size free
- [ ] Port 8080 (or chosen port) free
- [ ] Network plan: how does the calling app reach this host? localhost / LAN IP / internal DNS?
- [ ] (Optional) Load balancer in front if multi-replica, see [Elasticsearch Integration](Elasticsearch-Integration#more-than-one-replica)

## Next

- [Bundling Guide](Bundling-Guide) - how to actually build the .tar.gz
- [Quick Start](Quick-Start) - first-deploy walkthrough
- [Troubleshooting](Troubleshooting) - VRAM OOM, CUDA mismatch, etc
