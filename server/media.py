import base64
import io
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Union

import catalog
from config import settings
from errors import BadRequest, JinaError, PayloadTooLarge


DEFAULT_MEDIA_BYTES = 10 * 1024 * 1024


def _media_limit() -> int:
    """Per-input ceiling: the catalog's, where the model sets one, else the
    default. An embedding model sees thumbnails; a page reader sees scans at
    print resolution, and the catalog is where that difference is recorded."""
    if catalog.is_known(settings.model_id):
        return catalog.spec_for(settings.model_id).max_media_bytes or DEFAULT_MEDIA_BYTES
    return DEFAULT_MEDIA_BYTES


MAX_MEDIA_BYTES = _media_limit()

# A URL in the request body is the CALLER's fetch, and refusing it in code
# protected nobody. The air gap is enforced by the network the container is
# given -- `verify-offline.sh` runs every image with `--network none` and proves a
# socket cannot open -- while `HF_HUB_OFFLINE` governs only what the container
# downloads on its own initiative at load time. Neither is weakened by reading
# a host the operator's own network can already reach, and the deployment this
# refusal actually broke is the ordinary one: images on an internal server.
#
# What stays enforced here is the blast radius. http(s) only, because a `file:`
# URL would read the container's filesystem rather than the caller's; one short
# budget, so a dead host does not hold a thread; the same byte ceiling as an
# inline payload; and a bounded redirect chain re-checked at every hop.
FETCH_TIMEOUT_S = 8.0
MAX_REDIRECTS = 3

IMAGE_MIMES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/gif",
    "image/bmp",
    "image/tiff",
    "image/avif",
    "image/heic",
    "image/svg+xml",
}
AUDIO_MIMES = {
    "audio/wav",
    "audio/x-wav",
    "audio/mp3",
    "audio/mpeg",
    "audio/flac",
    "audio/ogg",
    "audio/m4a",
    "audio/x-m4a",
    "audio/opus",
}
VIDEO_MIMES = {
    "video/mp4",
    "video/avi",
    "video/x-msvideo",
    "video/quicktime",
    "video/x-matroska",
    "video/webm",
    "video/x-flv",
    "video/x-ms-wmv",
}
PDF_MIME = "application/pdf"

# Jina's own media parts: `{"image": ...}` and its siblings, keyed by modality
# with no `type`, each read as this MIME type when the bytes do not say.
JINA_MEDIA_MIMES = {
    "image": "image/jpeg",
    "audio": "audio/wav",
    "video": "video/mp4",
    "pdf": PDF_MIME,
}

# RFC 3986's scheme. Base64 has no colon, so a value that has one is a URL.
_URL_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")


@dataclass(frozen=True)
class PdfDocument:
    """A PDF as the caller sent it, not yet rendered.

    Parsing only recognises it. Whether this model takes PDF, and whether the
    PDF is alone in the request, are decided before a page is rendered, so a
    refused request never pays for rasterising.
    """

    raw: bytes

    def page_count(self) -> int:
        """Read from the page tree, without rendering anything."""
        import pypdfium2 as pdfium

        try:
            pdf = pdfium.PdfDocument(self.raw)
        except pdfium.PdfiumError as e:
            raise BadRequest(f"Invalid PDF file: {e}")
        try:
            return len(pdf)
        finally:
            pdf.close()


def _decode_b64(b64_str: str) -> tuple:
    """
    Decode a base64 string in raw or data-URL format.
    Returns (raw_bytes, mime_type).

    Accepts:
    - Raw base64: "iVBORw0KGgo..."
    - Data URL:   "data:image/png;base64,iVBORw0KGgo..."
    """
    mime_type = ""
    data = b64_str.strip()
    if data.startswith("data:"):
        try:
            header, data = data.split(",", 1)
            mime_type = header.split(";")[0][5:]  # strip "data:"
        except ValueError:
            raise BadRequest("Malformed data URL")
    try:
        raw = base64.b64decode(data)
    except Exception as e:
        raise BadRequest(f"Invalid base64 encoding: {e}")
    if len(raw) > MAX_MEDIA_BYTES:
        raise PayloadTooLarge(
            f"Media too large: {len(raw):,} bytes exceeds {MAX_MEDIA_BYTES:,} byte limit"
        )
    return raw, mime_type


class _SchemeCheckedRedirects(urllib.request.HTTPRedirectHandler):
    """urllib follows redirects to ftp: as well. Re-check every hop."""

    max_redirections = MAX_REDIRECTS

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _require_fetchable(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


# No proxy handler and no cookie jar: whatever the operator configured for the
# container is what a caller's URL gets, with no state carried between requests.
_OPENER = urllib.request.build_opener(_SchemeCheckedRedirects)


def _require_fetchable(url: str) -> None:
    scheme = urllib.parse.urlsplit(url).scheme.lower()
    if scheme not in ("http", "https"):
        raise BadRequest(
            f"Unsupported URL scheme '{scheme or 'none'}'. Media is read from "
            f"http, https, or an inline data: URL. A file: or gs: URL would "
            f"read the container's own disk and credentials, not yours."
        )


def _fetch(url: str) -> tuple:
    """Retrieve caller-supplied media. Returns (raw_bytes, mime_type)."""
    _require_fetchable(url)
    try:
        with _OPENER.open(url, timeout=FETCH_TIMEOUT_S) as response:
            # One byte over the limit is enough to know, and stops a hostile
            # or mistaken URL from being read into memory in full.
            raw = response.read(MAX_MEDIA_BYTES + 1)
            mime = (response.headers.get_content_type() or "").lower()
    except JinaError:
        # A refused redirect already says exactly what was wrong; wrapping it
        # in "could not be read" buries the scheme name inside a parenthesis.
        raise
    except urllib.error.HTTPError as exc:
        raise BadRequest(f"{url} answered {exc.code} {exc.reason}")
    except Exception as exc:
        raise BadRequest(
            f"{url} could not be read ({type(exc).__name__}: {exc}). This "
            f"container reaches only what its network allows; send the media "
            f"inline as a data: URL if the host is not reachable from here."
        )
    if len(raw) > MAX_MEDIA_BYTES:
        raise PayloadTooLarge(
            f"{url} is over the {MAX_MEDIA_BYTES:,} byte limit for one input"
        )
    return raw, mime


def load_bytes(url: str) -> tuple:
    """An image reference resolved to (raw_bytes, mime_type) under the same
    scheme check and byte limit as every other input, and bounded from its
    header, untouched otherwise: for a caller that hands the bytes on to a
    decoder of its own rather than decoding them here."""
    if url.startswith("data:"):
        raw, mime = _decode_b64(url)
    else:
        raw, mime = _fetch(url)
    return raw, _bounded_image_mime(raw, mime)


def _image_pixel_limit() -> float:
    from PIL import Image

    if catalog.is_known(settings.model_id):
        limit = catalog.spec_for(settings.model_id).max_image_pixels
        if limit:
            return limit
    return Image.MAX_IMAGE_PIXELS or float("inf")


def _bounded_image_mime(raw: bytes, hint: str) -> str:
    """Apply the pixel bound from the header alone, and name the codec.

    ``Image.open`` parses only the header, so the bound is decidable before a
    bitmap is ever allocated, which is the point when the decoder that will
    allocate one is not this process's: a model engine's image processors
    set ``Image.MAX_IMAGE_PIXELS`` to None on import, so a page past Pillow's
    own guard would otherwise expand without limit there. Bytes that are not
    an image are refused here too, rather than failing inside the engine.
    """
    from PIL import Image

    try:
        image = Image.open(io.BytesIO(raw))
        width, height = image.size
        mime = Image.MIME.get(image.format or "", "")
    except Image.DecompressionBombError:
        raise PayloadTooLarge("Image too large: exceeds the decode limit.")
    except Exception as e:
        raise BadRequest(f"Cannot decode image: {e}")
    limit = _image_pixel_limit()
    if width * height > limit:
        raise PayloadTooLarge(
            f"Image too large: {width}x{height} exceeds the {limit:,}-pixel decode limit."
        )
    return mime or _detect_mime(raw, hint) or "application/octet-stream"


def _from_url_or_data(url: str, default_mime: str = "") -> list:
    """A media reference, however the caller wrote it down."""
    if url.startswith("data:"):
        raw, mime = _decode_b64(url)
    else:
        raw, mime = _fetch(url)
    return [_bytes_to_st_input(raw, mime or default_mime)]


def _from_jina_value(part: dict, key: str) -> list:
    """Jina's ``{"image": ...}``, read as the hosted API reads it: an http(s)
    URL, a data: URL, or bare base64.

    The scheme is matched rather than parsed: ``urlsplit`` caches its
    arguments, and this value can be megabytes of base64.
    """
    value = part[key]
    if not isinstance(value, str) or not value:
        raise BadRequest(f"{key} must be a URL, a data: URL, or base64")
    if _URL_SCHEME.match(value):
        return _from_url_or_data(value, JINA_MEDIA_MIMES[key])
    raw, _ = _decode_b64(value)
    return [_bytes_to_st_input(raw, JINA_MEDIA_MIMES[key])]


def _detect_mime(raw: bytes, hint: str = "") -> str:
    """Detect MIME type from magic bytes; fall back to hint."""
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if raw[:2] == b"\xff\xd8":
        return "image/jpeg"
    if len(raw) >= 6 and raw[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return "audio/wav"
    if len(raw) >= 3 and raw[:3] == b"ID3":
        return "audio/mp3"
    if len(raw) >= 4 and raw[:4] == b"fLaC":
        return "audio/flac"
    if len(raw) >= 12 and b"ftyp" in raw[4:12]:
        return "video/mp4"
    if len(raw) >= 4 and raw[:4] == b"\x1a\x45\xdf\xa3":
        return "video/webm"
    if raw[:5] == b"%PDF-":
        return PDF_MIME
    return hint


def _bytes_to_st_input(raw: bytes, mime_hint: str = ""):
    """
    Convert raw bytes to the input type expected by sentence-transformers encode().
    - image/* -> PIL.Image.Image
    - audio/* or video/* -> io.BytesIO (sentence-transformers accepts bytes/BytesIO)
    - application/pdf -> PdfDocument, rendered later by ``rasterize_pdf``
    """
    mime = (_detect_mime(raw, mime_hint) or mime_hint).lower()

    if mime == PDF_MIME:
        return PdfDocument(raw)

    if mime in IMAGE_MIMES:
        from PIL import Image

        try:
            img = Image.open(io.BytesIO(raw))
            img.load()
            return img
        except Exception as e:
            raise BadRequest(f"Cannot decode image: {e}")

    if mime in AUDIO_MIMES or mime in VIDEO_MIMES:
        return io.BytesIO(raw)

    # Unknown MIME: attempt image decode, fall back to BytesIO
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(raw))
        img.load()
        return img
    except Exception:
        return io.BytesIO(raw)


def rasterize_pdf(document: PdfDocument, limits: dict) -> list:
    """One RGB image per page, rendered the way the hosted API renders them.

    The hosted API uses poppler through pdf2image's defaults, which render the
    MediaBox and size a page at ceil(points * dpi / 72). pdfium renders the
    CropBox by default and lands a pixel over that when the product is a whole
    number, so both are corrected here. poppler itself is a system binary these
    images do not carry.

    Every page is measured before any is rendered, so an oversized page anywhere
    refuses the document before a bitmap is allocated.
    """
    import pypdfium2 as pdfium

    if len(document.raw) > limits["max_bytes"]:
        raise PayloadTooLarge(
            f"PDF too large: {len(document.raw):,} bytes exceeds the "
            f"{limits['max_bytes']:,} byte limit."
        )
    try:
        pdf = pdfium.PdfDocument(document.raw)
    except pdfium.PdfiumError as e:
        raise BadRequest(f"Invalid PDF file: {e}")
    try:
        count = len(pdf)
        if count == 0:
            raise BadRequest("PDF has no pages.")
        if count > limits["max_pages"]:
            raise BadRequest(
                f"PDF has too many pages: {count} (max: {limits['max_pages']})."
            )
        dpi = limits["dpi"]
        sizes = []
        for index in range(count):
            page = pdf[index]
            page.set_cropbox(*page.get_mediabox())
            width, height = (math.ceil(points * dpi / 72 - 1e-6) for points in page.get_size())
            if width * height * 3 > limits["max_decoded_bytes"]:
                raise PayloadTooLarge(
                    f"PDF page {index + 1} is too large to rasterize: "
                    f"{width}x{height} px at {dpi} dpi. Reduce the page dimensions."
                )
            sizes.append((page, width, height))
        from PIL import Image

        images = []
        for index, (page, width, height) in enumerate(sizes):
            try:
                image = page.render(scale=dpi / 72).to_pil()
                images.append(image.crop((0, 0, width, height)).convert("RGB"))
            except pdfium.PdfiumError as e:
                raise BadRequest(f"Failed to render PDF page {index + 1}: {e}")
            except Image.DecompressionBombError:
                # Pillow's own pixel ceiling, which a model's byte limit can
                # sit above: refused the same way, rather than as a 500.
                raise PayloadTooLarge(
                    f"PDF page {index + 1} is too large to rasterize: "
                    f"{width}x{height} px at {dpi} dpi. Reduce the page dimensions."
                )
        return images
    finally:
        pdf.close()


def _url_of(part: dict, key: str) -> str:
    """Both spellings are in the wild: `{"image_url": "http..."}` and
    `{"image_url": {"url": "http..."}}`."""
    value = part.get(key, "")
    url = value.get("url", "") if isinstance(value, dict) else value
    if not isinstance(url, str) or not url:
        raise BadRequest(f"{key} must be a URL or a data: URL")
    return url


def _parse_typed_base64(item: dict, key: str, default_mime: str) -> list:
    """Parse image_base64 / audio_base64 / video_base64 typed fields."""
    inner = item.get(key, "")
    if isinstance(inner, str):
        raw, mime = _decode_b64(inner)
        mime = mime or default_mime
    elif isinstance(inner, dict):
        raw, mime = _decode_b64(inner.get("base64", inner.get("data", "")))
        mime = mime or inner.get("mime_type", inner.get("mimeType", default_mime))
    else:
        raise BadRequest(f"Invalid value for '{key}'")
    return [_bytes_to_st_input(raw, mime)]


def _parse_content_part(part: dict) -> list:
    """
    Parse a single content-array part into a list of ST-compatible inputs.

    Handles:
    - {"type": "text", "text": "..."}
    - {"image": "https://..." | "data:..." | "<base64>"}            (Jina; also audio, video, pdf)
    - {"type": "image", "format": "base64", "value": "..."}         (Elastic format)
    - {"type": "image_url", "image_url": {"url": "https://..."}}    (Cohere/Voyage)
    - {"type": "image_base64", "image_base64": "data:..." | {...}}
    - {"type": "audio_base64", "audio_base64": "data:..." | {...}}
    - {"type": "video_base64", "video_base64": "data:..." | {...}}
    - {"type": "pdf_base64", "pdf_base64": "data:..." | {...}}
    - {"inlineData": {"mimeType": "...", "data": "..."}}             (Gemini format)
    """
    if not isinstance(part, dict):
        raise BadRequest(f"Content part must be a dict, got {type(part).__name__}")

    t = part.get("type", "")

    if _is_text_part(part):
        return [part.get("text", "")]

    # Elastic Inference Service: {"type": "image", "format": "base64", "value": "..."}
    if t == "image" and part.get("format") == "base64":
        raw, mime = _decode_b64(part["value"])
        return [_bytes_to_st_input(raw, mime or "image/jpeg")]

    # Cohere/Voyage: {"type": "image_url", "image_url": {"url": "..."}}
    if t == "image_url":
        return _from_url_or_data(_url_of(part, "image_url"))

    # Voyage: {"type": "video_url", "video_url": "..."}
    if t == "video_url":
        return _from_url_or_data(_url_of(part, "video_url"), "video/mp4")

    # Gemini: {"inlineData": {"mimeType": "...", "data": "..."}}
    if "inlineData" in part:
        inline = part["inlineData"]
        raw, _ = _decode_b64(inline.get("data", ""))
        return [_bytes_to_st_input(raw, inline.get("mimeType", ""))]

    # Typed base64 formats
    if t == "image_base64" or "image_base64" in part:
        return _parse_typed_base64(part, "image_base64", "image/jpeg")
    if t == "audio_base64" or "audio_base64" in part:
        return _parse_typed_base64(part, "audio_base64", "audio/wav")
    if t == "video_base64" or "video_base64" in part:
        return _parse_typed_base64(part, "video_base64", "video/mp4")
    if t == "pdf_base64" or "pdf_base64" in part:
        return _parse_typed_base64(part, "pdf_base64", PDF_MIME)

    # Jina: {"image": "..."} and likewise audio, video and pdf -- untyped, as
    # its {"text": ...} is.
    if not t:
        for key in JINA_MEDIA_MIMES:
            if key in part:
                return _from_jina_value(part, key)

    raise BadRequest(f"Unknown content part type: '{t}'")


def _parse_openai_item(item) -> list:
    """
    Parse one element of the OpenAI `input` array into a list of ST-compatible inputs.

    Returns a list:
    - [str]          -> plain text (len 1)
    - [PIL.Image]    -> single image (len 1)
    - [BytesIO]      -> single audio/video (len 1)
    - [x, y, ...]    -> fused multimodal parts (len > 1, caller wraps in tuple)

    Supported formats:
    1. "plain text"
    2. {"type": "text", "text": "..."} or {"text": "..."}
    3. {"image": "..."}, {"audio": "..."}, {"video": "..."}, {"pdf": "..."}     (Jina)
    4. {"type": "image", "format": "base64", "value": "..."}                    (Elastic)
    5. {"type": "image_base64", "image_base64": {"base64": "...", "mime_type": "..."}}
    6. {"type": "audio_base64", "audio_base64": {"base64": "...", "mime_type": "..."}}
    7. {"type": "video_base64", "video_base64": {"base64": "...", "mime_type": "..."}}
    8. {"content": [...]}  fused multimodal block -> parts merged into ONE embedding
    """
    if isinstance(item, str):
        return [item]

    if not isinstance(item, dict):
        raise BadRequest(f"Input item must be str or dict, got {type(item).__name__}")

    # Fused content block: {"content": [...]}
    if "content" in item and isinstance(item["content"], list):
        parts = []
        for p in item["content"]:
            parts.extend(_parse_content_part(p))
        return parts

    # Single-part item: delegate to content-part parser
    return _parse_content_part(item)


def _is_text_part(part: dict) -> bool:
    """`{"type": "text", ...}` is OpenAI's spelling; a bare `{"text": ...}` with
    no discriminator is Jina's own TextDoc, which the public API accepts in
    `input` and which `documents` already accepts on the rerank side."""
    t = part.get("type", "")
    return t == "text" or (not t and "text" in part)


def is_media(item) -> bool:
    """Whether an `input` item would decode to something other than text, read
    off its shape alone.

    This is what the text-only refusal has to be decided on. Decoding is the
    exposure -- the image decoder runs on the caller's bytes -- so a model that
    does not take images must refuse before `_parse_openai_item` ever sees the
    item, and `{"text": ...}` must still pass on it. Anything that is neither a
    string nor a dict is left to the parser, whose error names the real
    problem.
    """
    if not isinstance(item, dict):
        return False
    if "content" in item and isinstance(item["content"], list):
        return any(isinstance(p, dict) and not _is_text_part(p) for p in item["content"])
    return not _is_text_part(item)


def fuse_content(content: list) -> Union[str, list]:
    """Flatten a content-part array into one fused embedding input.

    A list of parts means one embedding over all of them, not one embedding
    each -- Cohere's `inputs[].content`, Voyage's `inputs[].content` and
    Gemini's `content.parts` all mean the same thing.
    """
    parts = []
    for part in content:
        parts.extend(_parse_content_part(part))
    if len(parts) > 1:
        return parts
    return parts[0] if parts else ""
