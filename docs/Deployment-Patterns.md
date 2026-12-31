Deployment guides for common use cases. Each scenario covers: the use case, which model to use, hardware sizing, and how to deploy.

```mermaid
flowchart LR
    classDef ask fill:#F5EFE2,stroke:#12233F,color:#12233F
    classDef rec fill:#FFFFFF,stroke:#12233F,color:#12233F
    classDef deploy fill:#F06A1F,stroke:#12233F,color:#12233F

    Q[Use case] --> SCN{Which scenario?}
    SCN --> S1[Semantic search
in offline ES]:::ask
    SCN --> S2[Replacing
OpenAI embeddings]:::ask
    SCN --> S3[Multilingual
support]:::ask
    SCN --> S4[Image
search]:::ask
    SCN --> S5[Code
search]:::ask
    SCN --> S6[Better
reranking]:::ask
    SCN --> S7[Scanned documents
to searchable text]:::ask

    S1 --> M1[jina-embeddings-v5-text-small
+ jina-reranker-v3.5]:::rec
    S2 --> M2[jina-embeddings-v5-text-nano
drop-in]:::rec
    S3 --> M3[jina-embeddings-v5-text-small
119+ languages]:::rec
    S4 --> M4[jina-clip-v2
text and image]:::rec
    S5 --> M5[jina-code-embeddings-1.5b]:::rec
    S6 --> M6[jina-reranker-v3.5
128K context]:::rec
    S7 --> M7[jina-ocr-v1
then an embedding model]:::rec
```

## Scenario A - Offline semantic search in Elasticsearch

**Situation**: a bank with an on-prem ES cluster, indexing internal research notes. No outbound internet.

**Use**: `jina-embeddings-v5-text-small` (multilingual, 1024-dim) for indexing + `jina-reranker-v3.5` for top-K reranking. Both fit on a single L4.

**Hardware**: 1x NVIDIA L4 (24 GB VRAM) per host, 100GB disk for both bundles + cache. Add a second replica behind a load balancer once one host no longer keeps up; [Sizing & Hardware -> Throughput math](Sizing-And-Hardware#throughput-math) gives the per-L4 rates to plan from. An ES endpoint takes one URL, so see [Elasticsearch Integration](Elasticsearch-Integration#more-than-one-replica) for the proxy in front.

**Deploy**:
1. On a connected machine, run `./scripts/pull-prebuilt.sh jina-embeddings-v5-text-small gpu` and `./scripts/pull-prebuilt.sh jina-reranker-v3.5 gpu`. Output: two `.tar.gz` files.
2. Transfer both to the target host (SCP, USB, or whatever your change-control process allows).
3. `docker load < ...` and `docker run --gpus all -p 8080:8080 ...` for each. Both containers listen on 8080 inside. The registrations below put them on two hosts, as [Elasticsearch Integration](Elasticsearch-Integration#register-a-reranker-and-rerank-results) does; on one host, publish the reranker on a second host port instead, as `docker-compose.multi.yml` does with 8081, and register that port.
4. Wire ES inference service to both:

```json
PUT _inference/text_embedding/jina-embed
{"service": "openai", "service_settings": {
  "url": "http://jina-host:8080/v1/embeddings",
  "model_id": "jina-embeddings-v5-text-small",
  "api_key": "not-needed"
}}

PUT _inference/rerank/jina-rerank
{"service": "cohere", "service_settings": {
  "url": "http://jina-rerank-host:8080/v1/rerank",
  "model_id": "jina-reranker-v3.5",
  "api_key": "not-needed"
}}
```

5. Index documents through the embedding inference and use the reranker on top-50 retrieval.

## Scenario B - Drop-in replacement for OpenAI embeddings

**Situation**: a SaaS company whose paying customers refuse to send their data to OpenAI.

**Use**: `jina-embeddings-v5-text-nano` (CPU-friendly, 768-dim). The smallest model that's still a credible quality replacement.

**Hardware**: a CPU host with 4 vCPU and 4GB RAM is fine at low sustained load; [Sizing & Hardware -> Runtime: GPU or CPU?](Sizing-And-Hardware#runtime-gpu-or-cpu) gives the point where a GPU pays off. Add a GPU sooner only if latency is critical.

**Deploy**:
```bash
docker load < jina-embeddings-v5-text-nano-cpu.tar.gz
docker run -d -p 8080:8080 jina/jina-embeddings-v5-text-nano:cpu
```

**Client change** - just rebase the OpenAI SDK URL:
```python
from openai import OpenAI
client = OpenAI(base_url="http://your-host:8080/v1", api_key="not-needed")
client.embeddings.create(model="jina-embeddings-v5-text-nano", input=["Hello"])
```

That's it: change `base_url` and set `model` to the deployed image's catalog id (or omit it). A stock OpenAI model name returns HTTP 400 naming the model this image serves.

## Scenario C - Multilingual support across 119+ languages

**Situation**: a global support-ticket triage system that must work in English, German, Spanish, Chinese, Japanese, Arabic.

**Use**: `jina-embeddings-v5-text-small`. Trained on 119+ languages with task-aware routing.

**Sizing**: ~3GB VRAM, fits anywhere. L4 or T4 if GPU.

**Tip**: use the `task` field. `retrieval.query` for search queries and `retrieval.passage` for the documents you index, `classification` for the triage classifier, `clustering` for grouping similar tickets. See [API Reference -> Embedding tasks](API-Reference#embedding-tasks).

## Scenario D - Image and text search

**Situation**: a fashion retailer that wants visual + text search ("red dress like this image, but in cotton").

**Use**: `jina-clip-v2` (multimodal embeddings, text and image in the same space).

**Hardware**: ~4GB VRAM.

**API call** (image + text fused into a single embedding):

```bash
curl http://host:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": [{"content": [
    {"type": "text", "text": "cotton dress"},
    {"type": "image", "format": "base64", "value": "<BASE64>"}
  ]}]}'
```

An `http(s)` image URL is also accepted and fetched by the server, but in an air-gapped network that fetch fails, so send the image as inline base64 or a `data:` URL there. Max 10 MB per input.

## Scenario E - Code search

**Situation**: dev tools company indexing 10M code files for repo search.

**Use**: `jina-code-embeddings-1.5b` (code-aware, 1536-dim) or `0.5b` for lighter deploys.

**Hardware**: 1.5b needs ~4GB VRAM. 0.5b runs on CPU for low-volume.

**Tip**: build per-language indexes, index code with `task: "nl2code.passage"` and send natural-language queries with `task: "nl2code.query"`. Code-specific reranking with `jina-reranker-v3.5` on top of the top-100.

## Scenario F - Better reranking on top of existing retrieval

**Situation**: already has a retrieval pipeline (BM25 or any embedding model), wants to add a strong reranker.

**Use**: `jina-reranker-v3.5` (128K context, multilingual, top-quality).

**Hardware**: ~3GB VRAM on the `:gpu` image. The `:cpu` image is bounded by host RAM rather than by top-K alone, because the whole request goes through one forward pass - size it from your largest request using [Reranker host memory](Sizing-And-Hardware#reranker-host-memory).

**Deploy** alongside existing system, no changes to retrieval:

```bash
curl http://rerank-host:8080/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "query": "best vector database for embeddings",
    "documents": ["...top 50 from your retriever..."],
    "top_n": 10
  }'
```

The 128K context is shared by the whole request, the query plus every document, so long documents (full pages, transcripts) fit without chunking only as long as the request as a whole does; see [Reranker host memory](Sizing-And-Hardware#reranker-host-memory).

## Scenario G - Hospital with HIPAA + sovereign data

**Situation**: hospital with patient records, must run in their data center, no AI vendor allowed.

**Use**: `jina-embeddings-v5-text-nano` or `text-small`. The smallest workable model lowers the audit/security review burden.

**Security properties for compliance review**:
- Model weights and dependencies run on the deployment host. No data or queries leave the environment.
- The container has `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` baked in, so the model fetches nothing at runtime. The one outbound code path is the media URL fetch, reachable only by a request to a multimodal model that carries an `http(s)` image, audio, video or PDF URL.
- The image is built once on a connected machine, transferred via the organisation's change-control process, and run on offline machines indefinitely.
- No license server, no phone-home, no telemetry.
- Source code is public on GitHub and is auditable.

The full set, with the network behaviour and a hardening checklist, is in [Security & Hardening](Security-And-Hardening).

## Scenario H - Scanned documents into searchable text

**Situation**: an archive of scanned contracts, forms or reports, as images or image-only PDFs, that has to become searchable without the pages leaving the network.

**Use**: `jina-ocr-v1` to turn each page into Markdown (tables as HTML, formulas as LaTeX), then an embedding model such as `jina-embeddings-v5.1-omni-small` or `jina-embeddings-v5-text-small` to index the text.

**Hardware**: a GPU with 24 GB or more, such as an L4; the OCR model has no CPU image. Run it on its own GPU, or, on a card larger than 24 GB, lower its memory share with `JINA_GPU_MEMORY_FRACTION` to put the embedding model on the same card. See [Sizing & Hardware -> Document OCR](Sizing-And-Hardware#document-ocr-jina-ocr-v1).

**Deploy**: render each PDF page to an image first (the model reads one page image per request), send it to the OCR container as [API Reference -> Document OCR](API-Reference#document-ocr-jina-ocr-v1) shows, and index what comes back:

```bash
docker run --gpus all --shm-size=2g -p 8080:8080 ghcr.io/jina-ai/jina-on-prem/jina-ocr-v1:gpu
```

Send several pages concurrently rather than one after another: the engine batches the requests in flight, so throughput rises with concurrency.

## Internal registry, Podman and systemd

![Image transfer through an internal registry](images/airgap-registry-transfer.svg)

### Internal registry across the air gap

Push the image to a registry the air-gapped side can reach from a connected machine, or carry one archive across with no network path:

```bash
# Connected machine, with Docker
docker pull ghcr.io/jina-ai/jina-on-prem/jina-embeddings-v5.1-omni-small:gpu
docker tag ghcr.io/jina-ai/jina-on-prem/jina-embeddings-v5.1-omni-small:gpu \
  registry.internal.example/jina/jina-embeddings-v5.1-omni-small:gpu
docker push registry.internal.example/jina/jina-embeddings-v5.1-omni-small:gpu

# No Docker daemon on the staging host: skopeo copies registry to registry
skopeo copy --override-os linux --override-arch amd64 \
  docker://ghcr.io/jina-ai/jina-on-prem/jina-embeddings-v5.1-omni-small:gpu \
  docker://registry.internal.example/jina/jina-embeddings-v5.1-omni-small:gpu

# No network path between the two sides: one archive crosses the gap, then push
skopeo copy --override-os linux --override-arch amd64 \
  docker://ghcr.io/jina-ai/jina-on-prem/jina-embeddings-v5.1-omni-small:gpu \
  docker-archive:jina-omni-small-gpu.tar
# on the other side, after carrying the archive:
skopeo copy docker-archive:jina-omni-small-gpu.tar \
  docker://registry.internal.example/jina/jina-embeddings-v5.1-omni-small:gpu

# On a Docker host that pulls from the internal registry
docker pull registry.internal.example/jina/jina-embeddings-v5.1-omni-small:gpu
docker tag registry.internal.example/jina/jina-embeddings-v5.1-omni-small:gpu jina/jina-embeddings-v5.1-omni-small:gpu
```

Add `--dest-tls-verify=false` or `--dest-creds user:pass` (or `docker login`) only when your registry needs them. A containerd node without Docker imports the archive with `sudo ctr -n k8s.io images import jina-omni-small-gpu.tar`. For Kubernetes, set `image:` in [`k8s/jina-on-prem.yaml`](https://github.com/jina-ai/jina-on-prem/blob/main/k8s/jina-on-prem.yaml) to the registry path. The manifest sets `imagePullPolicy: IfNotPresent`, so a moving tag can reuse a cached image; use an immutable `-<sha>` tag where published or a digest. For a private registry, create a pull secret and attach it to the pod's service account:

```bash
kubectl -n jina-on-prem create secret docker-registry regcred \
  --docker-server=registry.internal.example --docker-username=USER --docker-password=PASS
kubectl -n jina-on-prem patch serviceaccount default \
  -p '{"imagePullSecrets":[{"name":"regcred"}]}'
kubectl -n jina-on-prem set image deployment/jina-embed \
  jina-embed=registry.internal.example/jina/jina-embeddings-v5.1-omni-small@sha256:<digest>
```

### Podman

Podman loads and saves the same archives (`podman load -i MODEL.tar.gz`, `podman save`). CPU images run with no extra flags. For GPU images, generate the NVIDIA CDI spec once on the host and pass the device:

```bash
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
podman run -d --restart=unless-stopped --name jina-nano -p 8080:8080 jina/jina-embeddings-v5-text-nano:cpu
podman run -d --restart=unless-stopped --name jina-omni --device nvidia.com/gpu=all --shm-size=2g \
  -p 8080:8080 jina/jina-embeddings-v5.1-omni-small:gpu
```

For restart on boot, enable `podman-restart.service` alongside `--restart=unless-stopped`, or run `podman run` from a systemd unit (adapt the unit below) or a Quadlet unit. Rootless Podman uses the same `--device nvidia.com/gpu=all` once the CDI spec is installed. Add `--security-opt label=disable` only if an SELinux policy blocks the bind mount or device.

### OpenShift

1. Create or use the namespace: `oc new-project jina-on-prem` (or `oc project jina-on-prem`).
2. Set the image in `k8s/jina-on-prem.yaml` by digest, or by an immutable tag where published.
3. Edit the manifest's `nodeSelector` (`nvidia.com/gpu.product: NVIDIA-L4` is a GKE label) and GPU tolerations to match your cluster's GPU nodes, and install the NVIDIA GPU operator or device plugin if needed.
4. Grant the SCC: `oc adm policy add-scc-to-user nonroot-v2 -z default -n jina-on-prem` (the SCC name varies by OpenShift version; use one that permits UID 65532 and `emptyDir`).
5. Remove the nginx `Ingress` block or replace it with an OpenShift `Route`.
6. Apply: `oc apply -f k8s/jina-on-prem.yaml`.

### systemd host

```ini
# /etc/systemd/system/jina-on-prem.service
[Unit]
Description=jina-on-prem
Requires=docker.service
After=docker.service

[Service]
Restart=always
RestartSec=5
ExecStart=/usr/bin/docker run --rm --name jina-embeddings --env-file /etc/jina-on-prem.env -p 127.0.0.1:8080:8080 jina/jina-embeddings-v5-text-nano:cpu

[Install]
WantedBy=multi-user.target
```

Create `/etc/jina-on-prem.env` (it can be empty, or carry `JINA_LICENSE_KEY=...`), then `sudo systemctl daemon-reload && sudo systemctl enable --now jina-on-prem`. For a GPU image add `--gpus all --shm-size=2g` to `ExecStart`.

## Next

- [Picking a Model](Picking-A-Model) - decision tree for model selection
- [Sizing & Hardware](Sizing-And-Hardware) - capacity planning per model
- [Quick Start](Quick-Start) - hands-on first-deploy walkthrough
