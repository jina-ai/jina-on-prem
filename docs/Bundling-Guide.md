How to build your own bundle from scratch. Use this when:

- The model you want isn't in the [prebuilt list](Model-Catalog)
- You need to pin different dependency versions
- Your policy routes base images and packages through an internal mirror (see Required outbound access)

Output: a single self-contained `.tar.gz`. Bundle once, transfer, run forever offline.

```
  connected builder   ──►  python jina-on-prem.py bundle  ──►  docker build
  (network + Docker)         (reads catalog.json)            stage 1: pinned deps into a venv
                                                              stage 2: HF download + patch
                                                              stage 3: COPY-only runtime, no RUN:
                                                                       venv + weights + server + OFFLINE=1
                                                                    │
                                                                    ▼
                                                    docker save | gzip ──► MODEL-cpu.tar.gz
                                                                    │
                                                                    │  SCP / USB / approved channel
                                                                    ▼
                                                          air-gapped host (Docker only)
                                                                    │
                                                                    ▼
                                                    docker load < tar.gz
                                                    docker run -p 8080:8080
```

## Prerequisites (connected machine)

| Requirement | Notes |
|---|---|
| Linux x86_64 | Ubuntu 22.04 tested. macOS works via Docker Desktop but slow |
| Docker 24+ with BuildKit | comes with modern Docker |
| Python 3.10+ | CLI is single-file, stdlib only |
| Disk: 100 GB or more | enough for one or two models, including the BuildKit cache; bundling the whole catalog takes several hundred GB |
| Network | see Required outbound access below |
| For GPU bundles | no GPU needed at build time; CUDA comes from the PyTorch wheels |

![bundle](images/cli-bundle-plan.svg)

Required outbound access during a connected build:

| Build | Hosts |
|---|---|
| Transformers images (all) | `huggingface.co`, `cgr.dev`, Wolfi package indexes (`packages.wolfi.dev/os`, `apk.cgr.dev/chainguard`), PyPI, `download.pytorch.org` |
| vLLM images (`jina-ocr-v1`, `jina-decision-v1`) | only `huggingface.co` and Docker Hub for `vllm/vllm-openai` |
| Official base stage only | `docker.elastic.co` |

A gated Hugging Face repository also needs `HF_TOKEN`. Behind a firewall, allow-list the hosts for the build you run before starting. The Dockerfiles reference these hosts directly and the CLI has no mirror flag; if policy blocks them, mirror the hosts and point Docker, pip and Hugging Face at the mirror through their usual configuration.

## Bundle on your own machine

Any Linux box with Docker. No GPU is needed at build time, even for a GPU bundle.

```bash
git clone https://github.com/jina-ai/jina-on-prem.git
cd jina-on-prem
python3 jina-on-prem.py bundle --model jina-embeddings-v5-text-nano --cpu-only --yes
```

## Optional: bundle on a cloud VM

Same output, different builder. Worth it when your own machine is not Linux x86_64 (macOS builds under emulation and is markedly slower), or is short on disk or on bandwidth for the weight download. Any Linux x86_64 machine with Docker works to bundle, on any cloud or on premises, and nothing in a build needs a GPU. On Google Cloud, [`scripts/bootstrap-gcp.sh`](https://github.com/jina-ai/jina-on-prem/blob/main/scripts/bootstrap-gcp.sh) sets one up in your own project, with Docker, the NVIDIA Container Toolkit and the repo already cloned; its options are described at the top of the script.

The script prints the SSH command when it finishes. From inside the VM:

```bash
cd ~/jina-on-prem
sg docker -c 'python3 jina-on-prem.py bundle --model jina-embeddings-v5-text-nano --cpu-only --yes'
```

`sg docker -c '...'` is only needed in the same session that installed Docker. After an SSH reconnect, plain `docker` works.

## CLI commands

![list](images/cli-list.svg)

```bash
python3 jina-on-prem.py list                              # all models
python3 jina-on-prem.py list --type embedding --verbose   # filter + extras
python3 jina-on-prem.py list --json                       # machine-readable

python3 jina-on-prem.py bundle                            # interactive picker
python3 jina-on-prem.py bundle --model MODEL              # GPU runtime
python3 jina-on-prem.py bundle --model MODEL --cpu-only   # CPU image
python3 jina-on-prem.py bundle --model MODEL --yes        # non-interactive (CI)

python3 jina-on-prem.py deploy --image PATH.tar.gz        # load + run (testing)
python3 jina-on-prem.py deploy --image MODEL-gpu.tar.gz --gpu   # GPU
# deploy also accepts --port, --detach and --name
python3 jina-on-prem.py serve --model MODEL               # no Docker, requires deps installed
python3 jina-on-prem.py serve --model MODEL --device cpu  # force CPU
```

Backward-compatible aliases: `pack` -> `bundle`, `load` -> `deploy`.

A gated Hugging Face model needs a token at bundle time. Pass it in the environment:

```bash
HF_TOKEN=hf_... python3 jina-on-prem.py bundle --model MODEL
```

`--hf-token` also exists, but a value given on the command line is visible in the process list for the whole build, so prefer the environment variable. `bundle` hands the token to `docker build` by name only, so it never appears on that command line either.

## Output

A successful bundle produces:

```
jina-embeddings-v5-text-nano-cpu.tar.gz       # for --cpu-only
jina-embeddings-v5-text-small-gpu.tar.gz      # for GPU runtime
```

Sizes: under 2 GB for the nano/small text models on CPU and 4-6 GB on GPU; multimodal models run larger. See [Sizing & Hardware -> Published image sizes](Sizing-And-Hardware#published-image-sizes).

## CPU vs GPU runtime

|  | CPU image | GPU image |
|---|---|---|
| Base image | `cgr.dev/chainguard/wolfi-base` | `cgr.dev/chainguard/wolfi-base`, with CUDA from the PyTorch wheels |
| Image size | weights plus a CPU-only torch | adds a few GB of CUDA runtime on top; see [Sizing & Hardware](Sizing-And-Hardware#published-image-sizes) |
| Runs on host with GPU | yes (ignores GPU) | yes |
| Runs on host without GPU | yes | yes, falls back to CPU (except the vLLM-served OCR and decision models, below) |
| Inference speed (rough estimate) | ~10x slower | full speed |
| Build wall-clock (rough estimate) | ~3-15 min | ~10 min to most of an hour, mostly downloading the CUDA wheels |

If unsure, build both. The runtime host decides which to load.

`jina-ocr-v1` and `jina-decision-v1` are GPU only: they are served on vLLM, so `bundle` builds them from `docker/Dockerfile.vllm` on vLLM's release image (`vllm/vllm-openai`, pinned by digest, pulled from Docker Hub), and `--cpu-only` refuses. The build machine needs to reach Docker Hub for that base, and those images are among the largest in the catalog; see [Sizing & Hardware -> Document OCR](Sizing-And-Hardware#document-ocr-jina-ocr-v1) and [Decision model](Sizing-And-Hardware#decision-model-jina-decision-v1).

## Base image

A bundle builds on Chainguard's `cgr.dev/chainguard/wolfi-base`, which anyone can pull, and installs Python 3.11 from Wolfi's package repository. The base is pinned by digest in `docker/Dockerfile.cpu` and `docker/Dockerfile.gpu`, and so are the `python-3.11` package and the OpenSSL it was built against, by version. These pins match the current Dockerfiles; older published images can carry older packages until they are rebuilt. Wolfi keeps older package versions available but does not promise to; a pin that no longer resolves fails the build at `apk add`, and the fix is the current Dockerfiles. The build machine needs to reach `cgr.dev`, the Wolfi package indexes (`packages.wolfi.dev/os` and `apk.cgr.dev/chainguard`), the Python package indexes, `download.pytorch.org` for the torch wheels, and Hugging Face. vLLM images need `huggingface.co` and Docker Hub for `vllm/vllm-openai`.

The prebuilt images use the same Dockerfiles on a distroless variant of the Wolfi Python base. Everything after the base is the same file, so a bundle installs the same Python packages. What differs is the operating system layer: a bundle keeps `wolfi-base`'s shell and `apk`, so an image scanner lists a few more packages in it than in a prebuilt image.

Bundling on this base is supported.

## Bundle wall-clock examples

Measured on 4 vCPU, 1x NVIDIA L4:

| Model | Runtime | Build time | Output size |
|---|---|---|---|
| jina-embeddings-v5-text-nano | cpu | 3.5 min | 766 MB |
| jina-embeddings-v5-text-small | gpu | 14 min | 4.4 GB |

GPU bundle wall-clock is dominated by downloading the PyTorch CUDA wheels.

## Disk hygiene during multi-model builds

Each bundle accumulates: built image + tarball + BuildKit cache. Reclaim between bundles:

```bash
docker builder prune -af      # reclaim BuildKit cache (always safe)
docker system prune -f        # remove dangling layers
rm jina-OLDMODEL-*.tar.gz     # remove tars you've already transferred
df -h /                       # confirm
```

The same loop bundles several models on one host - each build is independent, so a failure part-way leaves the earlier bundles intact.

## Transfer to the air-gapped machine

The `.tar.gz` is one self-contained file. Move it however your policy allows:

| Channel | Notes |
|---|---|
| SCP | fastest if both ends are on a routable network |
| SFTP / FTPS | if SCP is blocked |
| Object storage (S3, GCS) | if the air-gapped side can reach it |
| USB / removable disk | true air-gap, sneakernet |
| Optical media (DVD, BD-R) | maximum-security data centre |
| Whatever your change-management process approves | regulated environments usually have a fixed channel |

On the target host:

```bash
docker load < jina-MODEL-cpu.tar.gz
docker run -d -p 8080:8080 jina/MODEL:cpu
curl http://localhost:8080/health

# GPU runtime
docker load < jina-MODEL-gpu.tar.gz
docker run -d --gpus all --shm-size=2g -p 8080:8080 jina/MODEL:gpu
```

For an internal registry, Podman, OpenShift or a systemd-managed host, see [Deployment Patterns -> Internal registry, Podman and systemd](Deployment-Patterns#internal-registry-podman-and-systemd).

That's the entire air-gapped deploy. The image has `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` baked in - any code path that would call out to Hugging Face fails immediately rather than silently downloading.

## Caveats worth knowing before you build

- Each model's `transformers` version is pinned. See [Troubleshooting -> Transformers version pins](Troubleshooting#transformers-version-pins).
- Rerankers do not all load the same way: v1, v2 and `jina-reranker-m0` use `CrossEncoder`, `jina-reranker-v3` and `v3.5` load their own ranking model, and ColBERT uses `pylate`. Handled in the server, relevant only if you `serve` directly.
- v5-omni and v5.1-omni models need ~30 GB free disk during build.
- The bundle deletes each model repo's `requirements.txt` to prevent runtime auto-upgrade. This is intentional.
- A GPU bundle can run for the better part of an hour, so run it under `nohup` or `tmux` and write the output tarball and log to persistent disk. On a preemptible or spot instance it will otherwise die with your session.

## Next

- [Quick Start](Quick-Start) - test the bundle you just built
- [API Reference](API-Reference) - what the server exposes
- [Troubleshooting](Troubleshooting) - build and deploy errors
