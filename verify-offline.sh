#!/bin/bash
# Air-gap test: prove an image serves with no network at all, and prove it
# cannot reach out.
#
# Runs every container with `--network none`, so egress is impossible rather
# than merely discouraged by HF_HUB_OFFLINE, and probes it over the container's
# own loopback via `docker exec`. A socket probe from inside then has to FAIL
# to reach huggingface.co, api.jina.ai and DNS.
#
# The endpoint comes from the container's own /health, not from the image name:
# jina-colbert-* serves /v1/rerank and the reader models serve
# /v1/chat/completions, neither of which matches a "reranker" substring.
#
# Inputs are real prose, long enough to exercise batching and tokenization. A
# request that merely returns HTTP 200 is not a pass: the response envelope is
# checked field by field, because an image that OOMs or returns a 500 for a
# realistic request can still answer a two-word one.
#
# Usage:
#   ./verify-offline.sh                    # every local jina/ image
#   ./verify-offline.sh jina/MODEL:cpu     # one image
#   GPU=1 ./verify-offline.sh IMAGE        # pass --gpus all

set -uo pipefail
LOGFILE="${LOGFILE:-test_results.log}"
GPU_ARGS=()
[ "${GPU:-0}" = "1" ] && GPU_ARGS=(--gpus all)
echo "=== Air-gap test $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" > "$LOGFILE"

PASSED=0
FAILED=0

# Sent to the container as a file so quoting survives docker exec.
read -r -d '' PROBE <<'PYEOF'
import json, os, sys, urllib.request, socket

BASE = "http://127.0.0.1:8080"
EN = ("It is a truth universally acknowledged, that a single man in possession "
      "of a good fortune, must be in want of a wife. However little known the "
      "feelings or views of such a man may be on his first entering a "
      "neighbourhood, this truth is so well fixed in the minds of the "
      "surrounding families, that he is considered the rightful property of "
      "some one or other of their daughters.")
ZH = "机器学习模型的生产部署需要考虑多个维度：推理延迟、吞吐量、硬件成本以及模型更新的持续集成与部署流程。"
QUERY = "How do teams deploy large language models efficiently in production?"
DOCS = [EN, ZH, "The Treaty of Westphalia in 1648 ended the Thirty Years' War."] * 5 + [EN]

def post(path, body):
    request = urllib.request.Request(
        BASE + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)

failures = []

health = json.load(urllib.request.urlopen(BASE + "/health", timeout=30))
endpoint = health.get("endpoint")
if not health.get("ready"):
    failures.append("health.ready is false")
if os.environ.get("VERIFY_GPU") == "1" and health.get("device") != "cuda":
    failures.append(f"device={health.get('device')!r} with GPU=1, expected 'cuda'")

if endpoint == "/v1/embeddings":
    body = post(endpoint, {"input": [EN, ZH]})
    for key in ("model", "object", "usage", "data"):
        if key not in body:
            failures.append(f"embeddings response missing {key}")
    if body.get("object") != "list":
        failures.append(f"object={body.get('object')!r}, expected 'list'")
    data = body.get("data", [])
    if len(data) != 2:
        failures.append(f"{len(data)} embeddings for 2 inputs")
    text_vector = None
    for item in data:
        vector = item.get("embedding") or item.get("embeddings")
        if not vector:
            failures.append("data item has no embedding")
        elif isinstance(vector[0], float) and all(v == 0.0 for v in vector):
            failures.append("embedding is all zeros")
        elif text_vector is None:
            text_vector = vector
    if len(data) == 2:
        first = data[0].get("embedding") or data[0].get("embeddings")
        second = data[1].get("embedding") or data[1].get("embeddings")
        if first and first == second:
            failures.append("different inputs returned the same vector")
    if not body.get("usage", {}).get("total_tokens"):
        failures.append("usage.total_tokens missing or zero")
    if health.get("multimodal"):
        # Omni models ship extra decoders (Pillow, av, librosa, pypdfium2). Exercise
        # each media path here so a missing shared library fails the air-gap gate.
        import base64, io, math, struct, wave
        from PIL import Image
        img = Image.new("RGB", (64, 64), "#e85d22")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        image_b64 = base64.b64encode(buf.getvalue()).decode()
        wav = io.BytesIO()
        with wave.open(wav, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / 16000))) for i in range(8000)))
        audio_b64 = base64.b64encode(wav.getvalue()).decode()
        stream = b"BT /F1 18 Tf 20 100 Td (Offline PDF test) Tj ET"
        pdf_objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        ]
        pdf = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for number, obj in enumerate(pdf_objects, 1):
            offsets.append(len(pdf))
            pdf.extend(f"{number} 0 obj\n".encode() + obj + b"\nendobj\n")
        xref = len(pdf)
        pdf.extend(f"xref\n0 {len(pdf_objects) + 1}\n0000000000 65535 f \n".encode())
        for off in offsets[1:]:
            pdf.extend(f"{off:010d} 00000 n \n".encode())
        pdf.extend(f"trailer\n<< /Size {len(pdf_objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
        pdf_b64 = base64.b64encode(bytes(pdf)).decode()
        # Every multimodal embedding model takes images. Only the omni models
        # take audio and PDF; v4 and clip accept images only and answer 400 for
        # the other two, which is not an air-gap failure.
        # A 1-frame 64x64 H.264 MP4, generated offline; exercises the video
        # decode path (PyAV) that the audio WAV probe does not touch.
        video_b64 = "AAAAIGZ0eXBpc29tAAACAGlzb21pc28yYXZjMW1wNDEAAAMVbW9vdgAAAGxtdmhkAAAAAAAAAAAAAAAAAAAD6AAAAfQAAQAAAQAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAkB0cmFrAAAAXHRraGQAAAADAAAAAAAAAAAAAAABAAAAAAAAAfQAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAEAAAABAAAAAAAAkZWR0cwAAABxlbHN0AAAAAAAAAAEAAAH0AAAAAAABAAAAAAG4bWRpYQAAACBtZGhkAAAAAAAAAAAAAAAAAABAAAAAIABVxAAAAAAALWhkbHIAAAAAAAAAAHZpZGUAAAAAAAAAAAAAAABWaWRlb0hhbmRsZXIAAAABY21pbmYAAAAUdm1oZAAAAAEAAAAAAAAAAAAAACRkaW5mAAAAHGRyZWYAAAAAAAAAAQAAAAx1cmwgAAAAAQAAASNzdGJsAAAAv3N0c2QAAAAAAAAAAQAAAK9hdmMxAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAEAAQABIAAAASAAAAAAAAAABFUxhdmM2Mi4xMS4xMDAgbGlieDI2NAAAAAAAAAAAAAAAGP//AAAANWF2Y0MBZAAK/+EAGGdkAAqs2UQmwEQAAAMABAAAAwAQPEiWWAEABmjr48siwP34+AAAAAAQcGFzcAAAAAEAAAABAAAAFGJ0cnQAAAAAAAAt0AAAAAAAAAAYc3R0cwAAAAAAAAABAAAAAQAAIAAAAAAcc3RzYwAAAAAAAAABAAAAAQAAAAEAAAABAAAAFHN0c3oAAAAAAAAC3QAAAAEAAAAUc3RjbwAAAAAAAAABAAADRQAAAGF1ZHRhAAAAWW1ldGEAAAAAAAAAIWhkbHIAAAAAAAAAAG1kaXJhcHBsAAAAAAAAAAAAAAAALGlsc3QAAAAkqXRvbwAAABxkYXRhAAAAAQAAAABMYXZmNjIuMy4xMDAAAAAIZnJlZQAAAuVtZGF0AAACrQYF//+p3EXpvebZSLeWLNgg2SPu73gyNjQgLSBjb3JlIDE2NSByMzIyMiBiMzU2MDVhIC0gSC4yNjQvTVBFRy00IEFWQyBjb2RlYyAtIENvcHlsZWZ0IDIwMDMtMjAyNSAtIGh0dHA6Ly93d3cudmlkZW9sYW4ub3JnL3gyNjQuaHRtbCAtIG9wdGlvbnM6IGNhYmFjPTEgcmVmPTMgZGVibG9jaz0xOjA6MCBhbmFseXNlPTB4MzoweDExMyBtZT1oZXggc3VibWU9NyBwc3k9MSBwc3lfcmQ9MS4wMDowLjAwIG1peGVkX3JlZj0xIG1lX3JhbmdlPTE2IGNocm9tYV9tZT0xIHRyZWxsaXM9MSA4eDhkY3Q9MSBjcW09MCBkZWFkem9uZT0yMSwxMSBmYXN0X3Bza2lwPTEgY2hyb21hX3FwX29mZnNldD0tMiB0aHJlYWRzPTIgbG9va2FoZWFkX3RocmVhZHM9MSBzbGljZWRfdGhyZWFkcz0wIG5yPTAgZGVjaW1hdGU9MSBpbnRlcmxhY2VkPTAgYmx1cmF5X2NvbXBhdD0wIGNvbnN0cmFpbmVkX2ludHJhPTAgYmZyYW1lcz0zIGJfcHlyYW1pZD0yIGJfYWRhcHQ9MSBiX2JpYXM9MCBkaXJlY3Q9MSB3ZWlnaHRiPTEgb3Blbl9nb3A9MCB3ZWlnaHRwPTIga2V5aW50PTI1MCBrZXlpbnRfbWluPTIgc2NlbmVjdXQ9NDAgaW50cmFfcmVmcmVzaD0wIHJjX2xvb2thaGVhZD00MCByYz1jcmYgbWJ0cmVlPTEgY3JmPTIzLjAgcWNvbXA9MC42MCBxcG1pbj0wIHFwbWF4PTY5IHFwc3RlcD00IGlwX3JhdGlvPTEuNDAgYXE9MToxLjAwAIAAAAAoZYiEABL//ujJ/MsqaJzUYFnBgotZpxzCPR0j/rkHZkvIIcFZB4uJwQ=="
        probes = {
            "image": {"input": [{"type": "image_base64", "image_base64": {"base64": image_b64, "mime_type": "image/png"}}]},
        }
        if "omni" in (health.get("model") or "").lower():
            probes["audio"] = {"input": [{"type": "audio_base64", "audio_base64": {"base64": audio_b64, "mime_type": "audio/wav"}}]}
            probes["video"] = {"input": [{"type": "video_base64", "video_base64": {"base64": video_b64, "mime_type": "video/mp4"}}]}
            probes["pdf"] = {"input": [{"type": "pdf_base64", "pdf_base64": {"base64": pdf_b64, "mime_type": "application/pdf"}}]}
        for kind, payload in probes.items():
            media_body = post(endpoint, payload)
            media_data = media_body.get("data") or []
            if not media_data:
                failures.append(f"{kind} embedding returned no data")
            if kind == "pdf" and len(media_data) != 1:
                failures.append(f"pdf returned {len(media_data)} vectors for a 1-page PDF")
            for item in media_data:
                vector = item.get("embedding") or item.get("embeddings")
                if not vector or (isinstance(vector[0], float) and all(v == 0.0 for v in vector)):
                    failures.append(f"{kind} embedding is missing or all zeros")
                elif kind in ("image", "audio", "video") and vector == text_vector:
                    failures.append(f"{kind} embedding equals the text embedding; media path ignored")
elif endpoint == "/v1/rerank":
    body = post(endpoint, {"query": QUERY, "documents": DOCS, "top_n": 5})
    for key in ("model", "object", "usage", "results"):
        if key not in body:
            failures.append(f"rerank response missing {key}")
    results = body.get("results", [])
    if len(results) != 5:
        failures.append(f"{len(results)} results for top_n=5 over {len(DOCS)} docs")
    scores = [r.get("relevance_score") for r in results]
    if scores != sorted(scores, reverse=True):
        failures.append(f"results not sorted descending: {scores}")
    if len(set(scores)) == 1:
        failures.append(f"every document scored identically ({scores[0]})")
    if any("document" not in r for r in results):
        failures.append("return_documents defaults true but document key is absent")
    omitted = post(endpoint, {"query": QUERY, "documents": DOCS,
                              "top_n": 2, "return_documents": False})
    if any("document" in r for r in omitted.get("results", [])):
        failures.append("return_documents=false still returned a document key")
elif endpoint == "/v1/decisions":
    body = post(endpoint, {
        "state": "Build failed after the API key rotation. Customers cannot publish.",
        "questions": {
            "team": {
                "type": "choice",
                "instructions": "Which team should take this?",
                "criteria": {"billing": "Charges and refunds",
                              "support": "Technical failures",
                              "sales": None},
            },
            "blocked": {"type": "noul"},
            "severity": {
                "type": "score",
                "instructions": "How severe is the customer impact?",
                "criteria": ["none", "low", "moderate", "high", "critical"],
            },
        },
    })
    for key in ("model", "usage", "answers"):
        if key not in body:
            failures.append(f"decision response missing {key}")
    if body.get("usage", {}).get("input_tokens", 0) <= 0:
        failures.append("usage.input_tokens missing or zero")
    answers = body.get("answers", {})
    if set(answers) != {"team", "blocked", "severity"}:
        failures.append(f"answers keys {sorted(answers)}")
    team = answers.get("team", {})
    if team.get("type") != "choice" or team.get("choice") not in ("billing", "support", "sales"):
        failures.append(f"choice answer malformed: {team}")
    if abs(sum(team.get("probabilities", {}).values()) - 1.0) > 1e-3:
        failures.append(f"choice probabilities do not sum to 1: {team.get('probabilities')}")
    if not 0.0 <= team.get("confidence", -1) <= 1.0:
        failures.append(f"choice answer missing confidence: {team}")
    blocked = answers.get("blocked", {})
    if blocked.get("type") != "noul" or not 0.0 <= blocked.get("noul", -1) <= 1.0:
        failures.append(f"noul answer malformed: {blocked}")
    severity = answers.get("severity", {})
    if severity.get("type") != "score" or not 0.0 <= severity.get("score", -1) <= 4.0:
        failures.append(f"score answer malformed: {severity}")
    if set(severity.get("probabilities", {})) != {"0", "1", "2", "3", "4"}:
        failures.append(f"score probabilities keys: {severity.get('probabilities')}")
    if not 0.0 <= severity.get("confidence", -1) <= 1.0:
        failures.append(f"score answer missing confidence: {severity}")
    if set(severity.get("legend", {})) != {"0", "1", "2", "3", "4"}:
        failures.append(f"score answer missing legend: {severity}")
    if body.get("usage", {}).get("output_tokens", 0) <= 0:
        failures.append("usage.output_tokens missing or zero")
    alias = post("/v1/systemone", {
        "state": "Build failed after the API key rotation.",
        "questions": {"blocked": {"type": "noul", "instructions": "Is the customer blocked?"}},
    })
    if set(alias.get("answers", {})) != {"blocked"} or alias.get("answers", {}).get("blocked", {}).get("type") != "noul":
        failures.append(f"/v1/systemone alias malformed: {alias}")
elif endpoint == "/v1/chat/completions":
    content = "Summarise in one sentence why batching matters for LLM inference."
    if health.get("multimodal"):
        # A page-reading model is asked to read a page, which is what a
        # text-only question would not prove. Rendered here with Pillow's
        # built-in bitmap font, so nothing is fetched or shipped for it.
        import base64, io
        from PIL import Image, ImageDraw
        page = Image.new("RGB", (640, 160), "white")
        ImageDraw.Draw(page).text((20, 40), "Offline verification page 2048", fill="black")
        buffer = io.BytesIO()
        page.save(buffer, format="PNG")
        content = [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,"
                + base64.b64encode(buffer.getvalue()).decode()}},
            {"type": "text", "text": "Transcribe the provided document image into "
                "a clean Markdown format, preserving the natural reading order."},
        ]
    body = post(endpoint, {"messages": [{"role": "user", "content": content}],
                           "max_tokens": 64})
    text = (body.get("choices") or [{}])[0].get("message", {}).get("content", "")
    if body.get("object") != "chat.completion":
        failures.append(f"object={body.get('object')!r}")
    if len(text.strip()) < 10:
        failures.append(f"generated only {len(text.strip())} characters")
    if "ocr" in (health.get("model") or "").lower():
        # The probe page is drawn with Pillow's bitmap font; a misread digit is
        # OCR quality, not an air-gap failure, so check that the page was read.
        lowered = text.lower()
        if "offline" not in lowered and "verification" not in lowered:
            failures.append(f"OCR answer did not read the probe page: {text[:160]!r}")
    if not body.get("usage", {}).get("completion_tokens"):
        failures.append("usage.completion_tokens missing or zero")
else:
    failures.append(f"unknown endpoint from /health: {endpoint!r}")

# Egress must be impossible, not merely disabled by env var.
egress = {}
for name, address in (("huggingface.co", ("huggingface.co", 443)),
                      ("api.jina.ai", ("api.jina.ai", 443)),
                      ("dns", ("8.8.8.8", 53))):
    try:
        connection = socket.create_connection(address, timeout=4)
        connection.close()
        egress[name] = "CONNECTED"
        failures.append(f"reached {name} from inside the container")
    except Exception as exc:
        egress[name] = type(exc).__name__

print(json.dumps({"endpoint": endpoint, "model": health.get("model"),
                  "device": health.get("device"), "egress": egress,
                  "failures": failures}))
sys.exit(1 if failures else 0)
PYEOF

test_image() {
    local IMAGE="$1"
    # '@' is legal in a reference and illegal in a container name, so digest
    # references become a valid name too.
    local NAME="airgap-$(echo "$IMAGE" | tr '/:.@' '----' | cut -c1-120)"
    echo "--- $IMAGE ---" | tee -a "$LOGFILE"

    # Running a GPU image without --gpus all silently exercises the CPU
    # fallback and would pass while the GPU path is broken. Every GPU tag
    # shape counts: :gpu, :gpu-opt, :gpu-cu118, and the -<sha> variants.
    local TAG="${IMAGE##*:}"
    if [[ "$TAG" == gpu* && "${GPU:-0}" != "1" ]]; then
        echo "  FAIL: GPU image requires GPU=1 (without --gpus all it would test the CPU fallback)" | tee -a "$LOGFILE"
        FAILED=$((FAILED + 1))
        return
    fi

    docker rm -f "$NAME" >/dev/null 2>&1
    if ! docker run --rm -d --name "$NAME" --network none --shm-size=2g \
            -e JINA_LICENSE_MODE=off -e VERIFY_GPU="${GPU:-0}" "${GPU_ARGS[@]+"${GPU_ARGS[@]}"}" "$IMAGE" >/dev/null; then
        echo "  FAIL: container would not start" | tee -a "$LOGFILE"
        FAILED=$((FAILED + 1))
        return
    fi

    local READY=0
    for i in $(seq 1 120); do
        sleep 5
        if docker exec "$NAME" python -c \
            "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=5)" \
            >/dev/null 2>&1; then
            READY=1
            echo "  ready after $((i * 5))s (no network)" | tee -a "$LOGFILE"
            break
        fi
        if ! docker ps -q -f "name=$NAME" | grep -q .; then
            echo "  FAIL: container exited during load" | tee -a "$LOGFILE"
            docker logs "$NAME" 2>&1 | tail -25 >> "$LOGFILE"
            FAILED=$((FAILED + 1))
            return
        fi
    done
    if [ "$READY" -eq 0 ]; then
        echo "  FAIL: never became ready within 600s" | tee -a "$LOGFILE"
        docker logs "$NAME" 2>&1 | tail -25 >> "$LOGFILE"
        docker kill "$NAME" >/dev/null 2>&1
        FAILED=$((FAILED + 1))
        return
    fi

    # docker cp, not a shell pipe: the image need not have a shell.
    local PROBE_FILE
    PROBE_FILE=$(mktemp)
    printf '%s\n' "$PROBE" > "$PROBE_FILE"
    # docker cp keeps mktemp's 0600 and lands it root-owned; the server is not root.
    chmod 644 "$PROBE_FILE"
    docker cp "$PROBE_FILE" "$NAME:/tmp/airgap_probe.py" >/dev/null
    rm -f "$PROBE_FILE"
    local OUTPUT
    OUTPUT=$(docker exec "$NAME" python /tmp/airgap_probe.py 2>&1)
    local RC=$?
    echo "  $OUTPUT" | tee -a "$LOGFILE"

    # transformers logs "A new version of the following files was downloaded
    # from <hub url>" whenever it stages a trust_remote_code .py at runtime.
    # Nothing is fetched -- --network none makes that impossible -- but it means
    # the build failed to pre-stage that code, and anyone reading the log
    # cannot tell the difference from a real egress attempt. Checked after the
    # probe too, because the first request can stage a module the load did not.
    local LEAKED=0
    if docker logs "$NAME" 2>&1 | grep -q "was downloaded from"; then
        LEAKED=1
        echo "  FAIL: model code staged at runtime, not at build time" | tee -a "$LOGFILE"
        docker logs "$NAME" 2>&1 | grep -A 3 "was downloaded from" >> "$LOGFILE"
    fi
    if [ "$RC" -eq 0 ] && [ "$LEAKED" -eq 0 ]; then
        echo "  PASS" | tee -a "$LOGFILE"
        PASSED=$((PASSED + 1))
    else
        echo "  FAIL" | tee -a "$LOGFILE"
        docker logs "$NAME" 2>&1 | tail -25 >> "$LOGFILE"
        FAILED=$((FAILED + 1))
    fi
    docker kill "$NAME" >/dev/null 2>&1
    echo "" | tee -a "$LOGFILE"
}

if [ $# -gt 0 ]; then
    test_image "$1"
else
    for image in $(docker images --format '{{.Repository}}:{{.Tag}}' | grep '^jina/'); do
        test_image "$image"
    done
    if [ "$PASSED" -eq 0 ] && [ "$FAILED" -eq 0 ]; then
        echo "FAIL: no jina/ images found; pass an image argument or pull one first" | tee -a "$LOGFILE"
        FAILED=$((FAILED + 1))
    fi
fi

echo "=== $PASSED passed, $FAILED failed ===" | tee -a "$LOGFILE"
[ "$FAILED" -eq 0 ]
