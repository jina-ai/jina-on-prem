Common questions with short answers.

## Business and licensing

**Do we need to buy a license?**
Commercial production use of most models needs one. Every catalog model is CC-BY-NC-4.0 except `jina-embeddings-v4` under the Qwen Research License and the Apache-2.0 models: the v2 text embeddings, `jina-embedding-b-en-v1`, `jina-clip-v1`, `jina-colbert-v1-en` and the v1 rerankers. CC-BY-NC-4.0 forbids commercial use without a license. Contact [Elastic sales](https://www.elastic.co/contact). The License column of the [Model Catalog](Model-Catalog) is authoritative.

**Can I evaluate without a commercial license?**
Yes. Any catalog model, including CC-BY-NC-4.0 models, may be downloaded and evaluated for internal, non-commercial testing from this repo or Hugging Face. Commercial or production use needs an Elastic commercial license. The Apache-2.0 models above are also free for commercial use. The deployment workflow is identical for every model except that the vLLM-served `jina-ocr-v1` and `jina-decision-v1` are GPU only.

**How do we issue a trial key for an on-prem client?**
Mint it on any machine with this repo: `python jina-on-prem.py keygen --sub "CLIENT" --days 14`. Send the client the `JINA-eyJ...` string printed on stdout, and they start the container with `-e JINA_LICENSE_KEY="JINA-eyJ..."`. A trial that must stop on its expiry date also sets `-e JINA_LICENSE_MODE=enforce -e JINA_LICENSE_GRACE_DAYS=0`; `enforce` alone keeps serving an expired key for the 14-day grace window. A key is unscoped unless `--category` (`text`, `multimodal`, `reranker`, `reader`, `decision`) restricts it, and `/health` reports the image's `category` with no key set. The key is the offline entitlement signal, not the commercial trial license, which still comes from [Elastic sales](https://www.elastic.co/contact). Steps: [Licensing](Licensing#issue-and-deploy-a-key).

**How is a CPU-only deployment metered?**
The software does not meter usage: there is no token counting for billing, no telemetry and no phone-home ([Licensing -> Capabilities and limits](Licensing#capabilities-and-limits)). CPU and GPU images run the same model and the same optional license key, which is an expiry signal only. Pricing is the same for CPU-only and GPU deployments; contact [Elastic sales](https://www.elastic.co/contact) for the quote.

**Is Jina On-Prem included in my Elastic Enterprise subscription?**
No. It is a separate commercial license with its own entitlement and pricing, and Elastic Inference Service (EIS) is a hosted service, not a self-managed deployment. Contact [Elastic sales](https://www.elastic.co/contact).

**Does `jina-decision-v1` have commercial support?**
No. `jina-decision-v1` is experimental: it is not sold commercially and has no support commitments. It is published for evaluation and integration testing.

**Where do the weights come from?**
Hugging Face Hub at bundle time, from `jinaai/` repositories. Once bundled, the offline deploy never touches Hugging Face. A gated or unavailable repository needs `HF_TOKEN`, or use the prebuilt image.

**Does this phone home or send telemetry?**
No. The toolkit has no analytics, no license server and no version-check ping. The license key is checked locally with an HMAC signature comparison. `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are baked into the image.

## Technical

**Is internet required during deploy?**
No. Internet is only needed during bundling, to download model weights and build dependencies. The bundle is a single `.tar.gz` transferred over any approved channel.

**Is a GPU required?**
No, but throughput is much lower on CPU. `jina-ocr-v1` and `jina-decision-v1` are GPU only. See [Sizing and Hardware](Sizing-And-Hardware).

**Which platforms and GPUs are supported?**
Prebuilt images are `linux/amd64` and run on Linux hosts with Docker 24+. CPU images run on any x86_64 Linux host. The Transformers GPU images cover NVIDIA Ampere, Ada and Hopper cards such as L4, A10G, A100 and H100, subject to the driver version in the image's `ai.jina.cuda.version` label. The vLLM-served `jina-ocr-v1` and `jina-decision-v1` images also run on Blackwell cards such as RTX PRO 6000, because they carry their own newer CUDA in the same label: the published `jina-ocr-v1:gpu` reports 12.9, `jina-decision-v1:gpu` reports 13.2, and an image bundled from this repo reports 13.2. The Transformers GPU images ship PyTorch's CUDA 12.6 wheels, which have no Blackwell kernels, and `bundle` passes no CUDA override: no Blackwell build of a Transformers image is tested. For hosts whose driver supports CUDA 11.8 but not 12.6, the four v5 embedding models (`jina-embeddings-v5-text-small`, `jina-embeddings-v5-text-nano`, `jina-embeddings-v5-omni-small`, `jina-embeddings-v5-omni-nano`) also publish a `:gpu-cu118` tag whose `ai.jina.cuda.version` label is 11.8. ARM64 hosts, including NVIDIA DGX Spark / GB10 and Grace servers, are not supported by the prebuilt GPU images: they are amd64 only, and QEMU emulation cannot use an NVIDIA GPU. There is no supported native arm64 GPU build path today. See [Sizing and Hardware -> Supported platforms](Sizing-And-Hardware#supported-platforms).

**Can I run multiple models on the same host?**
Yes. Each model is a separate container on its own port. One L4 (24 GB) comfortably holds two models that need about 3 GB each. `jina-ocr-v1` and `jina-decision-v1` pre-allocate most of a 24 GB card; lower `JINA_GPU_MEMORY_FRACTION` to share the GPU with another container.

**Does it support Kubernetes?**
Yes. It is a stateless container with one HTTP port. A sample manifest with probes, security context and `/dev/shm` is in [`k8s/jina-on-prem.yaml`](https://github.com/jina-ai/jina-on-prem/blob/main/k8s/jina-on-prem.yaml).

**Can I run it on Apple Silicon?**
Only for development. Prebuilt images are `linux/amd64`; a CPU image runs under `--platform linux/amd64` emulation, slowly. For native arm64 development, `python jina-on-prem.py serve` works with the model's catalog pins, but `serve` forces the CPU device when CUDA is absent (it sets `CUDA_VISIBLE_DEVICES=""`) and CPU autocast stays fp32 on Apple Silicon because `JINA_CPU_AUTOCAST=auto` enables bf16 only on CPUs that report AMX or AVX512_BF16. `JINA_DTYPE` applies to CUDA/vLLM model paths only, not CPU or MPS. Mac is not a supported production deployment target.

**Will it work with our load balancer or WAF?**
Yes. It serves plain HTTP/JSON. Add TLS, authentication headers and IP allow-lists at the load balancer.

**What if the model upstream is removed from Hugging Face?**
The bundle has the weights frozen. The deployed container keeps working regardless of upstream changes.

## Integration

**Is it OpenAI-compatible?**
Yes. `POST /v1/embeddings` accepts and returns the OpenAI schema. Point `openai.OpenAI(base_url=...)` at the deployment and send this image's catalog id (or omit `model`); a stock OpenAI model name such as `text-embedding-3-small` returns HTTP 400 naming the model this image serves.

**Does it work with Elasticsearch inference service?**
Yes for text embeddings and rerankers: register embeddings as `service: openai` and rerankers as `service: cohere`. Multimodal embeddings cannot be registered through Elasticsearch's local `openai` text-embedding service today. The `jinaai` service is hosted-cloud only. See [Elasticsearch Integration -> Limits in Elasticsearch](Elasticsearch-Integration#limits-in-elasticsearch).

**Is `jina-embeddings-v5.1-omni` available through EIS?**
Not yet. It is available on the hosted Jina API, jina-on-prem and Hugging Face; EIS enablement is still pending. On-prem it ships as `jina-embeddings-v5.1-omni-small` and `-nano`, and you call the container directly or through your own proxy in front of Elasticsearch.

**Can Elasticsearch `document_extraction` use an air-gapped Reader?**
No. The `document_extraction` task type calls Jina Reader through EIS; a self-hosted cluster with network access can reach it through Cloud Connect, but an air-gapped cluster cannot, and Elasticsearch does not accept a custom endpoint for an open-source Reader deployment. `jina-ocr-v1` is available on-premise and can be called by your application to convert page images to Markdown before indexing, but it is not wired into Elasticsearch's `document_extraction` task. `ReaderLM-v2` and `reader-lm-*` are separate HTML-to-Markdown generation models, not the Jina Reader product.

**Does it work with LlamaIndex, LangChain or Haystack?**
Yes. Any framework that accepts an OpenAI-compatible or Cohere-compatible endpoint works. Point `base_url` at the deployed host.

**Can one container serve embeddings and reranking?**
No. One container hosts one model. Run two containers for two models.

**Does the Gemini schema work with the Google AI SDK?**
The endpoint shape matches `models/{model}:embedContent` and `:batchEmbedContents`. SDK clients that call those URLs work; clients that require Google's auth flow do not, since this is an in-network endpoint with no auth.

## Operations

**How do I update to a new model version?**
Build a new bundle on the connected machine, transfer it, run `docker load`, point the load balancer at the new container and drain the old one. There is no state to migrate. Re-embed existing vectors when the model changes; vectors from different model generations are not interchangeable.

**How do I monitor it?**
`GET /health` for liveness and readiness probes. Use your usual HTTP metrics for request rate, latency and error codes. The container has no `/metrics` endpoint, but `/health` carries a `throughput` block after it has served a request, and every inference response carries `X-Jina-Elapsed-Ms` and `X-Jina-Tok-Per-S` headers.

**How do I know embeddings are deterministic across deploys?**
The same bundle, hardware, dtype, request shape and batch composition produce the same output. Across GPU types, between `:gpu` and `:gpu-opt`, and with different batch composition, expect tiny floating-point differences; compare with cosine similarity. dtype is fp16 by default, or the catalog's `gpu_dtype` where set (the multilingual v2 text models set float32; `jina-embeddings-v2-base-en` uses the default). The listwise rerankers run bf16 on CUDA.

**Can I rotate models without downtime?**
Yes. Use blue/green at the load balancer: bring up a second container on another port, switch the target and tear down the old one.

**What logs does the container emit?**
FastAPI access logs, model load messages and warnings. Use `docker logs <container>`. Request payloads are not logged.

**What is the image CVE and rebuild policy?**
Images use Wolfi and distroless bases, with the vLLM release image as the documented exception. Images are rebuilt for dependency and base-image security fixes through Elastic's scanning process, and each image reports its runtime CUDA version in a label. A dependency or torch update can change numerics, so we verify outputs against reference results before publishing a rebuilt image. Pin production deployments by digest. No image can promise zero CVEs; report a finding through [Support](Support).

**Can I patch the model to fix accuracy on our task?**
No. Quality is baked into the frozen weights. Better quality on a task comes from a newer model generation, which you adopt as a migration. We maintain the runtime, dependencies and quantized builds of the same weights, not learned behaviour. See [Product and Model Lifecycle](Product-And-Model-Lifecycle).

## Model-specific questions

**Does `jina-ocr-v1` return structured fields or JSON?**
It returns Markdown for one page image, with tables as HTML and formulas as LaTeX. For structured extraction, pass that Markdown to an LLM or parser. Rotated pages and blank pages are known weak cases; check them in your evaluation.

**Why are probabilities from `jina-decision-v1` not bit-identical between calls?**
No sampling is involved. vLLM's default kernels sum in an order that depends on the batch, and the NVFP4 checkpoint amplifies rounding. A repeat-variation report on the hosted stack measured a median change of 0.03, more than 0.1 for 14% of repeat pairs, and up to 0.40; across boots, NVFP4 decisions flipped for 2.5% of choice questions, 2.0% of noul and 5.8% of score (0.4%, 0.7% and 0% on fp16). Treat differences at that scale as noise and prefer `choice` over `noul`. vLLM batch-invariant mode gives bit-identical answers but adds 36-52% median latency at low concurrency and is not enabled here. Under 24 GB, the image serves 32K tokens per question rather than the 256K native context.

**Are `jina-embeddings-v5.1-omni` embeddings compatible with v5 indexes?**
For `retrieval`, text embeddings share the vector space with the same-size `jina-embeddings-v5-text` model, so an existing v5-text retrieval index can be queried with text, image, audio or video embeddings from v5.1 without reindexing. `jina-embeddings-v5.1-omni-nano` also shares its space for `clustering`; `text-matching` and `classification` differ, and on `jina-embeddings-v5.1-omni-small` only `retrieval` shares it, so re-embed for those tasks. v5.1-omni vectors are not interchangeable with v5-omni vectors. Source: Hugging Face v5.1-omni model cards.

**Why do the v5.1-omni parameter counts differ from the announcement?**
The catalog counts parameters with all four task adapters: 1.22B for nano and 2.13B for small. Merging one adapter leaves 0.95B and 1.56B, the counts rounded to 0.9B and 1.6B in the launch post. The image bundles the base repository with all four adapters.

**What does "multimodal" mean on each model?**
The v5.1 and v5 omni models accept text, image, audio, video and PDF. `jina-embeddings-v4` accepts text and image. `jina-clip-v1` and `jina-clip-v2` accept text and image. `jina-reranker-m0` is a multimodal model in the catalog, but this server scores text query and document pairs only; image queries and image documents are not accepted. `jina-ocr-v1` accepts a page image. Other models are text only.

**Does a video input include its audio track?**
No. A video input embeds its frames; its audio track is not extracted automatically. Send the audio as a separate part in the same `content` block to embed both. See [API Reference -> Multimodal inputs](API-Reference#multimodal-inputs).

## Next

- [Product and Model Lifecycle](Product-And-Model-Lifecycle) - support and maintenance policy
- [Troubleshooting](Troubleshooting) - errors and fixes
- [Deployment Patterns](Deployment-Patterns) - applied use cases
- [API Reference](API-Reference) - request and response shapes
