**Run Jina AI's embedding, reranker, reader, document OCR and decision models on your own infrastructure, with no outbound network calls.**

![bundle flow](images/pixel-bundle-flow.png)

For first-time deployments, start with **[Why On-Prem](Why-On-Prem)**, then **[Quick Start](Quick-Start)**. For developers integrating the API into an application, start with **[API Reference](API-Reference)**.

## At a glance

```
    PHASE 1 (network)                              PHASE 2 (offline)
    ─────────────────                              ─────────────────

  ┌────────────────┐    USB / SCP / disk    ┌────────────────┐    port 8080
  │ connected host │   ──────────────────►  │ air-gapped host│   ──────►  app
  │                │       .tar.gz          │                │
  │ jina-on-prem.py │                        │  docker load   │  Jina / OpenAI
  │   bundle       │                        │  docker run    │  Cohere / Gemini / Voyage
  └────────────────┘                        └────────────────┘
        │                                          │
        ▼                                          ▼
  download weights                          serve embeddings,
  + deps from HF Hub                        reranking, readers, OCR, decisions
  docker build                              zero outbound calls
```

That's the whole product. The connected machine has internet to fetch model weights and dependencies. Everything is baked into a single Docker image and exported as a `.tar.gz`. The offline machine only needs Docker.

![demo](images/03-deploy.gif)

## What's supported

- **Models**: Jina embeddings (v5.1, v5, v4, v3, v2), rerankers, ColBERT, CLIP, ReaderLM, VLM, `jina-ocr-v1` for document OCR (a page image in, Markdown out), and `jina-decision-v1` for closed decisions (state + questions in, probabilities out). See [Model Catalog](Model-Catalog).
- **5 API schemas simultaneously**: Jina, OpenAI, Cohere, Google Gemini, Voyage AI - drop-in for any client.
- **Multimodal**: text + image + audio + video on omni/clip/v4 models.
- **GPU and CPU**: same model can be packaged either way, except the vLLM-served OCR and decision models, which are GPU only.
- **Elasticsearch inference service**: works out of the box as a `service: openai` endpoint for `text_embedding` and a `service: cohere` endpoint for `rerank`. See [Elasticsearch Integration](Elasticsearch-Integration).

## Pick your starting point

| You are... | Start here |
|---|---|
| Evaluating jina-on-prem | [Why On-Prem](Why-On-Prem), then [Deployment Patterns](Deployment-Patterns) |
| Comparing this against Ollama / vLLM / ONNX / hosted API | [Comparison vs alternatives](Comparison) |
| A developer integrating the API | [API Reference](API-Reference) |
| Building a new bundle from scratch | [Bundling Guide](Bundling-Guide) |
| Rolling out a new model version | [Versioning & Updates](Versioning-And-Updates) |
| Reviewing this for security or compliance | [Security & Hardening](Security-And-Hardening) |
| Wiring it into Elasticsearch | [Elasticsearch Integration](Elasticsearch-Integration) |
| Checking a license key or the commercial terms | [Licensing](Licensing) |
| Hitting an error | [Troubleshooting](Troubleshooting), then [Support](Support) |

## License note

v5 and v3 models are **CC-BY-NC-4.0** and v4 is under the Qwen Research License: commercial use of any of them needs a license. Contact [Elastic sales](https://www.elastic.co/contact). The v2 text embeddings, `jina-clip-v1`, `jina-colbert-v1-en` and the v1 embedding and reranker models are Apache-2.0 and free for any use. The License column of the [Model Catalog](Model-Catalog) is authoritative.
