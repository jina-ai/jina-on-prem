**Run Jina AI's embedding, reranker, reader, document OCR and decision models on your own infrastructure. The server makes no outbound calls of its own; the only fetch is an `http(s)` media URL carried in a request.**

![bundle flow](images/bundle-flow.svg)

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
  docker build                              no outbound calls of its own
```

That's the whole product. The connected machine has internet to fetch model weights and dependencies. Everything is baked into a single Docker image and exported as a `.tar.gz`. The offline machine only needs Docker.

![demo](images/terminal-deploy-v2.svg)

## What's supported

- **Models**: Jina embeddings (v5.1, v5, v4, v3, v2, v1, code), rerankers, ColBERT, CLIP, ReaderLM, `jina-ocr-v1` for document OCR (a page image in, Markdown out), and `jina-decision-v1` for closed decisions (state + questions in, probabilities out). See [Model Catalog](Model-Catalog).
- **5 API schemas simultaneously**: Jina, OpenAI, Cohere, Google Gemini, Voyage AI - drop-in for any client.
- **Multimodal**: text + image + audio + video + PDF on the v5.1 and v5 omni models; text + image on the clip models; text + image on v4.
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

Every catalog model is **CC-BY-NC-4.0** except `jina-embeddings-v4` under the Qwen Research License and the Apache-2.0 models: the v2 text embeddings, `jina-embedding-b-en-v1`, `jina-clip-v1`, `jina-colbert-v1-en` and the v1 rerankers. Commercial production use of the non-Apache models needs a license from [Elastic sales](https://www.elastic.co/contact). The License column of the [Model Catalog](Model-Catalog) is authoritative.
