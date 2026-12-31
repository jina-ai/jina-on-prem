What the container does and does not do on a network, and what you have to add around it. Written to be quotable in a security questionnaire: every claim here is checkable against the image or the source.

> **The one thing to configure before production:** the server has no authentication. Anyone who can reach port 8080 can use it. Put it behind something that authenticates, and do not expose the port beyond your own network.

## What the container does on a network

| | |
|---|---|
| Listens on | TCP 8080, plain HTTP |
| Authenticates requests | **No**, see [Authentication](#authentication) |
| Encrypts in transit | **No**; terminate TLS in front of it, see [TLS](#tls) |
| Calls out on its own initiative | **No**: no license server, no telemetry, no update check, no model download |
| Calls out when a request asks it to | Only for an `http(s)` media URL the request itself contains, on a multimodal model; see [The one outbound path](#the-one-outbound-path) |
| Runs as | uid 65532, not root, see [Run it as a non-root user](#run-it-as-a-non-root-user) |
| Writes outside the container | Nothing. No volume is required; the model lives in the image |

## Properties for a compliance review

- Model weights and dependencies run on your host. No data or queries leave your environment.
- `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are baked into the image, so the model-loading paths cannot fetch anything at runtime.
- No license server, no phone-home, no telemetry, no usage reporting. The optional [license key](Licensing) is verified locally with an HMAC comparison and never contacts anything.
- The image is built once on a connected machine, transferred through your change-control process, and runs on disconnected machines indefinitely.
- The CLI and the server source are Apache-2.0 and auditable. Model weights carry their own license, per the [Model Catalog](Model-Catalog).
- The image contents are fixed at build time. Pull by digest, or by the immutable `-<sha>` tag where published rather than the moving `:cpu` / `:gpu` tags, if your process requires the bytes to be pinned (`jina-decision-v1` and the two `jina-embeddings-v5.1-omni` images publish no `-<sha>` tag, so pin those by digest).

For the request lifecycle and a step-by-step of why nothing leaves, see [Why On-Prem → What "air-gap" means in this project](Why-On-Prem#what-air-gap-means-in-this-project). To prove it on your own hardware, see [Verifying the air gap](Troubleshooting#verifying-the-air-gap).

## Authentication

There is none. The server does not read an `Authorization` header, has no API-key concept, and does not distinguish callers. This is deliberate: it is designed to sit inside a perimeter you already control, and adding a second credential system would be one more thing to rotate in an environment where rotation is expensive.

It means the port is the access control, so:

- **Never publish 8080 to an untrusted network.** Bind it to localhost (`-p 127.0.0.1:8080:8080`) when the caller is on the same host, or to an internal interface only.
- **Put a reverse proxy in front** if more than one team or application calls it: nginx, Envoy, HAProxy or your existing API gateway, doing authentication and TLS in one place.
- **Use network policy as the real boundary.** In Kubernetes, a `NetworkPolicy` restricting ingress to the calling namespace is stronger than anything the container could check itself.

`GET /health` is unauthenticated by design and returns no request data: model id, device, readiness, the schema list, and license status. Treat it as safe to expose to your monitoring, and note that it does reveal which model you run. With a license key set, it also reveals who the key is issued to (`licensed_to`), the purchase it names (`order_product_id`) and its expiry.

## TLS

The server speaks plain HTTP. Terminate TLS in front of it, in the same reverse proxy that authenticates, and keep the hop from proxy to container on a network you control, or on localhost.

There is no configuration to make the container itself serve HTTPS, and adding one would mean shipping certificate handling and rotation into an image that is meant to be replaced rather than reconfigured.

## The one outbound path

A **multimodal** model accepts an image, audio, video or PDF input, and that input may be given as an `http(s)` URL. When a request contains one, the server reads it. That is the only code path in the container that opens an outbound connection, and a request has to ask for it.

What constrains it:

- **Text-only models refuse before fetching.** Every schema checks that the model accepts media before it decodes or fetches an input, so a media request to a text-only model returns 400 without opening a connection. Only a multimodal model fetches an `http(s)` media URL carried in a request, under the limits below.
- **Only `http` and `https`.** A `file:`, `gs:`, `s3:` or any other scheme is rejected with a 400, and a redirect to one of them is rejected too, because the redirect handler re-checks the scheme rather than trusting the first URL.
- **10 MB per input, unless the model's catalog entry sets `max_media_bytes`, plus a fetch timeout and a redirect limit**, the constants at the top of `server/media.py`. A large or slow URL fails the request instead of holding the worker.
- **Your network decides whether it resolves.** With `--network none`, or with an egress policy, the fetch simply fails and the request returns an error.

If you want the capability without the fetch, send media inline, as base64 or a `data:` URL. Inline media never touches the network.

## Custom model code, and why `trust_remote_code` is forced on

Jina's models ship their own modeling code alongside the weights, which `transformers` loads only when `trust_remote_code` is enabled. The server enables it unconditionally: it replaces `transformers.dynamic_module_utils.resolve_trust_remote_code` with a function that always returns `True`.

The container does not execute whatever a model repository serves it, because the same offline guarantee applies:

- **The code is baked in at bundle time** on the connected machine that built the image, from the model revision pinned in `models/catalog.json` for that build. It is a normal part of the image layers.
- **At runtime the container cannot fetch code.** `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are set, so there is no path by which a new or changed module could arrive. The prompt that `trust_remote_code` normally guards has nothing left to guard.
- **The bundle deletes each model repository's own `requirements.txt`** after download, because some `trust_remote_code` paths will otherwise `pip install` from it at load time. Nothing installs at runtime.

So the audit question is not "will it run remote code" but "what code is in this image", and that is answerable: the module files are in the image, and the catalog records the revision a build from this tree pins, while the image digest pins the exact bytes you run.

## Run it as a non-root user

The image sets `USER 65532`, so the server runs as a non-root user without any flag. Nothing in it needs root: it reads the model from the image and listens on 8080. The prebuilt images are also distroless, with no shell or package manager to run anything else; an image you bundle yourself keeps the shell and `apk` of its base (see [Bundling Guide -> Base image](Bundling-Guide#base-image)).

The exception is a model served on vLLM, any catalog entry whose `runtime` starts with `vllm_` (`jina-ocr-v1`, `jina-decision-v1`). Its image is built on vLLM's own release image, which carries a C toolchain because the engine compiles its GPU kernels at runtime, so it is not distroless and a scanner will report what every vLLM-based serving image carries: an OS userland, Python packaging tools, the CUDA runtime. It still runs as `USER 65532`, still reads only its baked model, still opens no outbound connection, and the air gap is still the network you give it. Treat its scan results the way you would any vLLM deployment's.

```bash
docker run --read-only \
  --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  -p 127.0.0.1:8080:8080 jina/MODEL:cpu
```

`--user` still works if your policy assigns its own uid, for example `--user 65534:65534`, and `--read-only` works with `/tmp` given as a tmpfs for Python's own scratch use. The image owns `/model_cache` as uid 65532 because the server would otherwise write `trust_remote_code` modules there on first load; a different uid or a read-only filesystem works because those modules are already in the image, so nothing is written there.

In Kubernetes the same settings live in a container `securityContext` with `readOnlyRootFilesystem: true`, `allowPrivilegeEscalation: false` and dropped capabilities; `runAsNonRoot: true` passes as it is because the image names its user by number. The shipped [`k8s/jina-on-prem.yaml`](https://github.com/jina-ai/jina-on-prem/blob/main/k8s/jina-on-prem.yaml) includes this security context, a startup probe, and a `/tmp` emptyDir for the read-only root.

GPU deployments need the NVIDIA runtime's device access, which is granted by `--gpus`, not by root.

## Image security and CVEs

Images use Wolfi and distroless bases, rebuilt periodically for base and dependency fixes, with the vLLM release image as the documented exception. Base-image and dependency security fixes go through Elastic's scanning process; no image promises zero CVEs. A dependency or torch update can change numerics, so rebuilt images are checked against reference outputs before release. Pin production images by digest and report a finding through [Support](Support).

## A hardening checklist

| | Why |
|---|---|
| Bind 8080 to localhost or an internal interface | There is no authentication in the server |
| Terminate TLS at a proxy in front | The server speaks plain HTTP |
| Authenticate at that proxy or gateway | Same reason |
| Run with `--read-only`, `--cap-drop ALL` | Nothing needs a writable filesystem or extra capabilities, and the image already runs as a non-root user |
| Pin the image by digest or `-<sha>` tag where published | `:cpu` and `:gpu` move when a new build is published; `jina-decision-v1` and the two `jina-embeddings-v5.1-omni` images publish no `-<sha>` tag, so use a digest |
| Restrict container egress at the network layer | Makes the request-carried media-URL path unusable and proves the air gap; text-only models refuse media before fetching |
| Scan the image on arrival | It is a normal OCI image; your existing scanner applies |

## Next

- [Why On-Prem](Why-On-Prem) - the request lifecycle and what "air-gap" means precisely
- [Licensing](Licensing) - the offline key, and what it does not do
- [Sizing & Hardware](Sizing-And-Hardware) - deployment topologies and redundancy
- [Support](Support) - reporting a problem without putting data in a public tracker
