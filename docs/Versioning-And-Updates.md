How to handle model upgrades, dependency bumps, and rollouts without downtime.

```mermaid
flowchart LR
    classDef step fill:#e8f0ff,stroke:#3b6ad6
    classDef done fill:#d9f5e0,stroke:#1f8f3a

    A[New bundle ready
on builder]:::step --> B[Stage on offline host
docker load < new.tar.gz]:::step
    B --> C[Start new container
on a different port]:::step
    C --> D[Switch LB target
to new port]:::step
    D --> E[Drain + remove
old container]:::done
```

## What a bundle pins

A bundle fixes the build inputs that most influence inference output:

- **Model weights** at the exact HF commit at bundle time
- **Tokenizer + processor** files
- **Python dependencies** at the versions declared in `models/catalog.json` `deps`
- **Server code** (`server/`) at the commit you built from
- **Base image**, Wolfi, pinned by digest in the Dockerfiles for Transformers images; the two vLLM images pin `vllm/vllm-openai` by digest (see [Bundling Guide -> Base image](Bundling-Guide#base-image))

Direct Python dependencies are pinned from the catalog `deps`; transitive dependencies are resolved at build time and are not pinned, so a zero-cache rebuild can move them. Compare outputs when rebundling.

This means the same bundle, dtype, hardware, request shape and batch composition give the same output. Expect tiny floating-point differences across GPU types, between `:gpu` and `:gpu-opt`, and with different batch composition.

## When to rebundle

| Trigger | What changes | Action |
|---|---|---|
| Upstream model release (e.g. v5.1) | `hf_repo` weights | Rebundle, redeploy |
| Server bug fix | `server/` | Rebundle (no model change), redeploy |
| Security CVE in a Python dep | Model deps and torch: `deps` in `catalog.json`. fastapi, starlette, uvicorn: the pins in `docker/Dockerfile.cpu` and `docker/Dockerfile.gpu` | Pin the patched version, verify outputs against reference results, then rebundle |
| Bigger context or new task type | `server/tasks.py` and the `task_enum` in `catalog.json` | Rebundle |
| New API schema added | `server/adapters/` | Rebundle |
| You want to test a different model | new bundle for new model | New bundle, deploy alongside |

## Zero-downtime rollout

The pattern is **blue/green** at the load balancer (or DNS, or kube service selector):

```mermaid
sequenceDiagram
    participant LB as Load balancer
    participant Old as jina-MODEL-v1
    participant New as jina-MODEL-v2

    Note over LB: All traffic -> Old
    New->>New: docker load + docker run on port 8081
    New->>New: curl /health -> ok
    LB->>LB: switch target to New (port 8081)
    Note over LB: All traffic -> New
    LB->>Old: drain (wait for in-flight)
    Old->>Old: docker stop
```

Concrete steps for a single host with two containers:

```bash
# old: jina-MODEL-v1, on port 8080, container name jina-blue
# new: jina-MODEL-v2 (just loaded), spin up on port 8081 / jina-green
docker load < jina-MODEL-v2-cpu.tar.gz
docker run -d --name jina-green -p 8081:8080 jina/jina-MODEL-v2:cpu
until curl -sf http://localhost:8081/health; do sleep 5; done   # 503 until the model is loaded
# Repoint upstream / load balancer to 8081 (or swap the published port via nginx)
# Drain old:
docker stop jina-blue
# once the green rollout is verified:
# docker rm jina-blue
```

For Kubernetes, use a normal `Deployment` rollout (`kubectl -n jina-on-prem set image deployment/jina-embed jina-embed=REGISTRY/MODEL:gpu-<sha>`, with the `-<sha>` tag your cluster's registry holds; where only the moving `:gpu` tag is published, pin by digest instead). Default rolling update handles this.

## Embedding determinism across versions

**Same bundle, same hardware, same input -> same output.** Expect tiny floating-point differences across GPU types, between `:gpu` and `:gpu-opt`, and with batch composition.

**Different bundle versions: not guaranteed.** Even minor transformers bumps can change rounding behavior. Before swapping the bundle in production:

1. Hash the embedding output on a representative sample (say 1000 docs).
2. Compute cosine similarity between old and new bundle outputs.
3. If similarity drops noticeably (e.g. < 0.99 average), re-index, don't just hot-swap. Otherwise downstream similarity scores will shift.

For most upstream model updates, embeddings *change* (that's the point). Plan a reindex window unless you've verified compatibility.

## Reindex strategy

Two patterns:

**Pattern A: full reindex window (simplest)**

1. Stand up the new model in parallel
2. Reindex the corpus through the new model
3. Cut over the search frontend to the new index
4. Drop old container + old index

Downtime: zero for inference, but search may degrade or be unavailable briefly during cutover unless you dual-index.

**Pattern B: dual-write (no downtime, more disk)**

1. Add the new model as a second inference endpoint
2. Update the indexing pipeline to write to *both* indexes
3. Backfill the new index for old docs
4. Cut search reads over to the new index
5. Stop dual-write, drop old index

Doubles disk usage during the transition. Use when you can't afford even brief read-side disruption.

## Catalog and dependency bumps

If you're maintaining a fork or pinning custom deps:

- `models/catalog.json` is the single source of truth for per-model versions.
- Each pin exists because that model needs a config class or attention implementation from one specific release; see [Troubleshooting -> Transformers version pins](Troubleshooting#transformers-version-pins) for how to read the pin out of the catalog. Loosen with care - many models ship a `requirements.txt` that the bundle phase deletes specifically to prevent runtime auto-upgrade.

## Pinning vs floating - guidance

**Pin exact versions** for:
- transformers, torch, sentence-transformers (these affect output)
- Any package the model's custom code imports

When in doubt, pin. Easier to relax later than to debug a regression in production.

## Rolling back

If a new bundle misbehaves:

```bash
docker stop jina-green
docker start jina-blue   # rollback to the stopped container, or:
docker load < jina-MODEL-v1-cpu.tar.gz && docker run -d --name jina-blue -p 8080:8080 ...
```

Keep the previous bundle's `.tar.gz` on disk (or in your artifact store) for at least one release cycle. Rollback is just another `docker load`.

## Change control on your side

In a regulated environment you will usually need to track:

| Item | Where to find it |
|---|---|
| Bundle SHA | `sha256sum jina-MODEL-cpu.tar.gz` |
| Image digest | `docker inspect --format='{{index .RepoDigests 0}}' jina/MODEL:cpu` for a pulled image. One loaded from a bundle tarball has no registry digest; use `--format='{{.Id}}'` there. |
| Source commit | The `<runtime>-<sha>` tag of a prebuilt image where published; `jina-decision-v1` and both `jina-embeddings-v5.1-omni` images publish no `-<sha>` tag yet, so pin those by digest. `LABEL org.opencontainers.image.source` names only the repo URL |
| Build date | `docker inspect --format='{{.Created}}' jina/MODEL:cpu` |
| Dependency lockfile | `models/catalog.json` `deps` block per model |

Have these ready before submitting a change-management ticket. Security teams often want to attest that a specific bundle came from a known source.

## Next

- [Product & Model Lifecycle (EOL)](Product-And-Model-Lifecycle) - how long a generation is maintained, and why a model is not patched like software
- [Sizing & Hardware](Sizing-And-Hardware) - capacity planning for the new version
- [Architecture](Architecture) - what's in the image
- [Troubleshooting](Troubleshooting) - regressions to watch for
