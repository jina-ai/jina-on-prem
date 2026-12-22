A deployed jina-on-prem server exposes five provider API schemas on the same port, plus the Jina decision contract. Pick whichever your client already speaks - they all hit the same model.

```
   client                        endpoint
   ────────────────────────────────────────────────────────────────
   Jina API client        ──►  POST /v1/embeddings           ┐
   OpenAI SDK             ──►  POST /v1/embeddings           │
   Voyage SDK             ──►  POST /v1/embeddings, /v1/multimodalembeddings │
   Cohere SDK             ──►  POST /v2/embed                ├──►  FastAPI server
   Google AI SDK          ──►  POST /v1/models/X:embedContent│         │
   reranker client        ──►  POST /v1/rerank, /v2/rerank   │         ▼
   reader / OCR           ──►  POST /v1/chat/completions     │   model.encode()
   decision               ──►  POST /v1/decisions            │
   ES inference           ──►  service: openai | cohere      ┘
                                                                       │
   GET /health  (status, schemas, multimodal flag)                     ▼
                                                              schema-specific
                                                              response shaper
                                                                       │
                                                                       ▼
                                                                   reply
```

| Schema | Endpoint | Drop-in for |
|---|---|---|
| Jina | `POST /v1/embeddings`, `POST /v1/rerank` | the hosted Jina API, byte-compatible |
| OpenAI | `POST /v1/embeddings` | OpenAI SDK, Elasticsearch inference, LlamaIndex, LangChain |
| Voyage AI | `POST /v1/embeddings` (with `input_type` / `output_dimension`), `POST /v1/multimodalembeddings` | Voyage SDK |
| Cohere | `POST /v2/embed`, `POST /v2/rerank` | Cohere SDK |
| Google Gemini | `POST /v1/models/{model}:embedContent`, `:batchEmbedContents` | Google AI SDK |
| Decision | `POST /v1/decisions`, `POST /v1/systemone` | the hosted Jina API `/v1/decisions`, System One alias |
| Utility | `GET /health` | health checks |

The Cohere schema is served on its v2 paths, which is what a current Cohere SDK calls.

The reader and OCR models serve `POST /v1/chat/completions` instead of an embedding endpoint - they generate text. The decision model serves `POST /v1/decisions`; its alias `POST /v1/systemone` answers the same request. Each model's `api_endpoint` field in the catalog says which endpoint it answers on, and so does `GET /health`.

### Document OCR (`jina-ocr-v1`)

One page image per request, as an `image_url` part (`http(s)` or a `data:` URL), with the instruction as a text part beside it. The answer is the page as Markdown: tables as HTML, formulas as LaTeX. The model is generative and returns Markdown, not structured JSON; pass the Markdown to an LLM if you need fields. Rotated and blank pages are known weak cases.

```bash
curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,'$(base64 < page.png | tr -d '\n')'"}},
    {"type": "text", "text": "Transcribe the provided document image into a clean Markdown format, preserving the natural reading order."}
  ]}],
  "stream": true
}'
```

This model is served on vLLM, and its chat route is vLLM's own OpenAI-compatible handler, so the request fields, `stream: true`, `finish_reason` and error bodies are vLLM's. Two images in one request, or a `max_tokens` above what the model generates, are refused with a 400 that names the problem. A PDF is not read directly: render each page to an image first. Deployment notes (GPU only, `--shm-size`, cold start): [README, Models served on vLLM](https://github.com/jina-ai/jina-on-prem#models-served-on-vllm).

### Decision model (`jina-decision-v1`)

One `state` and 1 to 128 closed `questions` keyed by id. Each question is a `choice` over 2 to 255 options, a `noul` (yes/no), or a `score` over 2 to 10 ordered levels. The answer carries a probability per option and no generated text. `POST /v1/systemone` is an alias of `POST /v1/decisions`.

```bash
curl http://localhost:8080/v1/decisions -H 'Content-Type: application/json' -d '{
  "model": "jina-decision-v1",
  "state": "Build failed after the API key rotation. Customers cannot publish.",
  "questions": {
    "team": {
      "type": "choice",
      "instructions": "Which team should take this?",
      "criteria": {"billing": "Charges and refunds", "support": "Technical failures", "sales": "Questions about buying"}
    },
    "blocked": {"type": "noul", "instructions": "Is the customer blocked right now?"},
    "severity": {"type": "score", "instructions": "How severe is the customer impact?",
                 "criteria": ["none", "low", "moderate", "high", "critical"]}
  }
}'
```

Response:

```json
{
  "model": "jina-decision-v1",
  "usage": {"input_tokens": 312, "output_tokens": 3, "total_tokens": 315},
  "answers": {
    "team": {"type": "choice", "choice": "support", "confidence": 0.925,
             "probabilities": {"billing": 0.02, "support": 0.95, "sales": 0.03}},
    "blocked": {"type": "noul", "noul": 0.97},
    "severity": {"type": "score", "score": 2.96, "confidence": 0.72,
                 "legend": {"0": "none", "1": "low", "2": "moderate", "3": "high", "4": "critical"},
                 "probabilities": {"0": 0.01, "1": 0.04, "2": 0.08, "3": 0.72, "4": 0.15}}
  }
}
```

Question fields:

| Type | `criteria` | Answer |
|---|---|---|
| `choice` | `{option: description or null}`, 2 to 255 options | `choice`, `probabilities` keyed by option, `confidence` |
| `noul` | optional `{"true": description, "false": description}` | `noul`, the probability of true/yes |
| `score` | list of 2 to 10 level descriptions, lowest first | fractional expected level in `score`, `probabilities` and `legend` keyed `"0"`..`"n-1"`, `confidence` |

`state` can be a string, object or array; non-strings are serialised as compact JSON. Each question's rendered prompt (state plus question) is limited to 32K tokens; the model's native context is 256K, and the image uses the hosted API's per-question 32K cap to fit a 24 GB card. `confidence` is not the probability that the answer is correct. Probabilities are not bit-deterministic: vLLM's default kernels sum in batch-dependent order and the NVFP4 checkpoint amplifies rounding. A repeat-variation report on the hosted stack measured a median change of 0.03, more than 0.1 in 14% of pairs, up to 0.40, and cross-boot decision flips of 2.5% choice, 2.0% noul and 5.8% score (0.4%, 0.7% and 0% on fp16); treat differences at that scale as noise and prefer `choice` over `noul`. Batch-invariant mode is bit-identical but adds 36-52% median latency at low concurrency and is not enabled. The model is experimental, has no support commitments, is not sold commercially, and is a text-only, GPU-only NVFP4 checkpoint served on vLLM. When migrating from Jev, send `model: jina-decision-v1` explicitly; the SDK default `jev-latest` returns 400. Deployment notes: [README, Models served on vLLM](https://github.com/jina-ai/jina-on-prem#models-served-on-vllm).

## Health

```bash
curl http://localhost:8080/health
```
```json
{"status":"ok","model":"jina-embeddings-v5-text-nano","category":"text","device":"cpu","ready":true,"multimodal":false,"endpoint":"/v1/embeddings","schemas":["jina","openai","voyage","gemini","cohere"],"license":{"mode":"warn","valid":false,"reason":"no_license","fail_open":true}}
```

## OpenAI / Voyage

```bash
curl -s http://localhost:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input": ["Hello world"]}'
```

Optional fields:

| Field | Schema | Notes |
|---|---|---|
| `model` | OpenAI / Voyage | accepted; echoed in response. The actual model is fixed by the container |
| `task` | (extension) | `retrieval.query`, `retrieval.passage`, `text-matching`, `classification`, `clustering` for v5; `retrieval.query`, `retrieval.passage`, `text-matching`, `classification`, `separation` for v3. A value outside the model's task list returns HTTP 400 naming the accepted values |
| `input_type` | Voyage | `query` / `document` - mapped to `task` automatically |
| `dimensions` | OpenAI | matryoshka truncation - any value up to the model's full output is accepted; the smallest trained width is per model, see the [Model Catalog](Model-Catalog) |
| `output_dimension` | Voyage | alias for `dimensions` |

Python:
```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="not-needed")
resp = client.embeddings.create(model="jina-embeddings-v5-text-nano", input=["Hello world"])
```

Matryoshka:
```bash
curl -s http://localhost:8080/v1/embeddings \
  -d '{"input":["Hello"], "dimensions": 128}' \
  -H 'Content-Type: application/json' \
  | jq '.data[0].embedding | length'
# 128
```

## Cohere

```bash
curl -s http://localhost:8080/v2/embed \
  -H 'Content-Type: application/json' \
  -d '{"texts": ["Hello world"], "input_type": "search_query"}'
```

Response shape (matches Cohere's `/v2/embed`):
```json
{
  "id": "...",
  "texts": ["Hello world"],
  "embeddings": {"float": [[ ... 768 floats ... ]]},
  "images": [],
  "meta": {...}
}
```

`input_type` -> `task` mapping:
- `search_query`, `query` -> retrieval (query side)
- `search_document`, `document` -> retrieval (passage side)
- `classification` -> classification
- `clustering` -> clustering (`separation` on v3)
- `image` -> no task; it goes with `images`, whose modality already says what the input is

## Gemini

```bash
# single
curl -s "http://localhost:8080/v1/models/jina-embeddings-v5-text-nano:embedContent" \
  -H 'Content-Type: application/json' \
  -d '{"content": {"parts": [{"text": "Hello"}]}, "taskType": "RETRIEVAL_QUERY"}'

# batch
curl -s "http://localhost:8080/v1/models/jina-embeddings-v5-text-nano:batchEmbedContents" \
  -H 'Content-Type: application/json' \
  -d '{"requests": [
    {"content": {"parts": [{"text": "first"}]}},
    {"content": {"parts": [{"text": "second"}]}}
  ]}'
```

Response uses Gemini's shape: `{"embedding": {"values": [...]}}` for single, `{"embeddings": [...]}` for batch.

`taskType` -> `task` mapping, where a value lists several tasks the first one the loaded model publishes wins:
- `TASK_TYPE_UNSPECIFIED` -> no task; the model's default
- `RETRIEVAL_QUERY` -> retrieval (query side)
- `RETRIEVAL_DOCUMENT` -> retrieval (passage side)
- `SEMANTIC_SIMILARITY` -> text-matching
- `CLASSIFICATION` -> classification
- `CLUSTERING` -> clustering, or separation
- `QUESTION_ANSWERING` -> qa, or retrieval (query side)
- `FACT_VERIFICATION` -> retrieval (query side)
- `CODE_RETRIEVAL_QUERY` -> nl2code, code, or retrieval (query side)

## Reranker

```bash
curl -s http://localhost:8080/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "best programming language for AI",
    "documents": [
      "Python is the most popular language for ML",
      "Bananas are yellow",
      "PyTorch and TensorFlow use Python"
    ],
    "top_n": 2
  }'
```

Response (Jina schema):
```json
{
  "model": "jina-reranker-v3.5",
  "object": "list",
  "usage": {"total_tokens": 42},
  "results": [
    {"index": 0, "relevance_score": 0.21, "document": {"text": "Python is the most popular..."}},
    {"index": 2, "relevance_score": -0.003, "document": {"text": "PyTorch and TensorFlow..."}}
  ]
}
```

Timing is reported in the `X-Jina-Elapsed-Ms` and `X-Jina-Tok-Per-S` response headers, not in the body. The Cohere response shape is served at `/v2/rerank`.

> Every container mounts all five schemas, but only the ones its model can serve return a result: a reranker answers `/v1/rerank` and `/v2/rerank`, and returns HTTP 400 on `/v1/embeddings` with a message naming the endpoint to use. Run one container per role.

## Multimodal inputs

The v5.1 and v5 omni models accept text, image, audio, video and PDF. `jina-clip-v1` and `jina-clip-v2` accept text and image; `jina-embeddings-v4` accepts text and image; `jina-reranker-m0` accepts text and image query/document pairs. Media can be sent as inline base64, as a `data:` URL, or as an `http(s)` URL that the server fetches under a size cap, a timeout and a redirect limit, the constants at the top of `server/media.py`. In an air-gapped network a URL fetch fails, so send media inline there. 10 MB per input by default; a model whose catalog entry sets `max_media_bytes` allows that much instead.

```bash
# Image-only embedding
curl -s http://localhost:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input": [{"type": "image_base64",
                   "image_base64": {"base64": "<B64>", "mime_type": "image/png"}}]}'

# Fused text + image -> single embedding
curl -s http://localhost:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input": [{"content": [
          {"type": "text", "text": "A red square"},
          {"type": "image", "format": "base64", "value": "<B64>"}
       ]}]}'
```

Text-only models return HTTP 400 with a helpful list of multimodal-capable model IDs if you send multimodal input. The catalog is the source of truth for each model's supported inputs.

### PDF (v5-omni / v5.1-omni)

The v5-omni and v5.1-omni models embed a PDF as one vector per page: each page is rendered to an image, and `data[i].index` is the page number, starting at 0. Send it as a `pdf_base64` part, or in any field that takes an image (a PDF is recognised by its bytes).

```bash
curl -s http://localhost:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input": {"type": "pdf_base64",
                 "pdf_base64": {"base64": "<B64>", "mime_type": "application/pdf"}}}'
```

A PDF must be the only input in the request. Next to other inputs, or in a `content` block with other parts, it is refused with HTTP 422. The page limit, the size limit and the render resolution are in the model's `pdf` entry in `models/catalog.json`. Gemini's `embedContent` returns one embedding per content, so it takes a single-page PDF and refuses a longer one with HTTP 422. Other multimodal models refuse PDF with HTTP 400.

## Embedding tasks

`task` is the high-leverage field. Embeddings optimized for retrieval differ from those for classification or clustering.

| Model family | Supported tasks |
|---|---|
| v5-text / v5-omni / v5.1-omni | `retrieval.query`, `retrieval.passage`, `text-matching` (default), `classification`, `clustering` |
| v4 | `retrieval.query`, `retrieval.passage`, `text-matching` (default), `code.query`, `code.passage` |
| code-embeddings | `nl2code.query` (default), `nl2code.passage`, and `.query` / `.passage` forms of `qa`, `code2code`, `code2nl`, `code2completion` |
| v3 | `retrieval.query`, `retrieval.passage`, `text-matching`, `classification`, `separation` |
| v2 / v1 | no task field; passed values are ignored |

The same model called with `retrieval.query` vs `retrieval.passage` (v3) returns **different** vectors - this is the asymmetric retrieval pattern.

## Elasticsearch integration

Register embeddings as `service: openai` pointed at `/v1/embeddings`, and rerankers as `service: cohere` pointed at `/v1/rerank` or `/v2/rerank`. Newer Elasticsearch versions, 9.5.3 among them, always call `/v2/rerank`, so a proxy in front has to pass it through. [Elasticsearch Integration](Elasticsearch-Integration) has the full walkthrough: endpoint registration, `semantic_text`, reranking, and running more than one replica behind a single URL.

## Auto-generated docs

Run the server and hit `GET /docs` for the FastAPI-generated Swagger UI - it's always in sync with the deployed code.

## Source of truth

Full request/response shapes: the adapters in [`server/adapters/`](https://github.com/jina-ai/jina-on-prem/tree/main/server/adapters), one module per schema.
