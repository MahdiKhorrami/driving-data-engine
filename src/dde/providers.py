"""Strict adapter for a real OpenAI-compatible multimodal model endpoint.

This module does not retry, cache, or manufacture model output. The job runner
owns retry policy and persisted work. HTTP errors deliberately omit response
bodies, headers, and request payloads so credentials and image data stay private.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from dde.schema import LABELS, validate_objects, validate_record


PROMPT_VERSION = "dde-road-annotation-v1"
PROMPT_TEMPLATE = """You are proposing annotations for human review, not making driving decisions.
The image is {width} pixels wide and {height} pixels high.
Locate visible instances of these exact classes: {labels}.
Return only a JSON object with one key, objects, whose value is a list.
Each object must contain exactly label and bbox. label must be an exact class name.
bbox must be [x1, y1, x2, y2] in ABSOLUTE PIXELS OF THE ORIGINAL IMAGE,
with 0 <= x1 < x2 <= {width} and 0 <= y1 < y2 <= {height}.
Do not use coordinates normalized to 0-1 or 0-1000. Do not invent hidden objects.
Do not include confidence scores, explanations, image IDs, or other keys.
Return an empty objects list if no requested objects are visible.
"""


class ProviderError(RuntimeError):
    """An upstream failure with a non-sensitive machine-readable category."""

    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def resolve_image_path(images_root: Path, image_path: str) -> Path:
    """Resolve symlinks before ensuring an image stays in the configured root."""
    root = Path(images_root).resolve(strict=True)
    path = (root / image_path).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("image_path must identify a file inside images_root")
    return path


def _parse_objects(content: str, width: int, height: int) -> list[dict]:
    if not isinstance(content, str):
        raise ProviderError("invalid_response", "Model content must be a string")
    text = content.strip()
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
        if match is None or "```" in match.group(1):
            raise ProviderError("invalid_output", "Expected one JSON object or one JSON fence")
        text = match.group(1).strip()
    try:
        data = json.loads(text)
        if not isinstance(data, dict) or set(data) != {"objects"}:
            raise ValueError("Expected exactly an objects key")
        objects = data["objects"]
        if not isinstance(objects, list) or len(objects) > 1000:
            raise ValueError("objects must be a list of at most 1000 entries")
        for obj in objects:
            if not isinstance(obj, dict) or set(obj) != {"label", "bbox"}:
                raise ValueError("Each object must contain exactly label and bbox")
            if obj["label"] not in LABELS:
                raise ValueError("Unsupported label")
        return validate_objects(objects, width, height)
    except (ValueError, TypeError, KeyError) as exc:
        raise ProviderError("invalid_output", "Model returned invalid annotation JSON") from exc


class OpenAIAnnotationProvider:
    """Send image bytes to an explicitly configured local or remote VLM server.

    base_url should end in /v1. Redirects and credentials embedded in URLs are
    rejected. Explicit API keys are read only for the Authorization header.
    """

    def __init__(
        self, base_url: str, model: str, api_key: str | None = None,
        timeout: float = 120, *, max_tokens: int = 2048,
        max_image_bytes: int = 20 * 1024 * 1024,
        model_revision: str | None = None,
        deployment_id: str | None = None,
    ):
        parts = urlsplit(base_url)
        if (parts.scheme not in {"http", "https"} or not parts.hostname
                or parts.username is not None or parts.password is not None
                or parts.query or parts.fragment):
            raise ValueError("base_url must be an HTTP(S) URL without credentials or query")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be nonempty")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if not isinstance(max_image_bytes, int) or max_image_bytes < 1:
            raise ValueError("max_image_bytes must be positive")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = float(timeout)
        self.max_tokens = max_tokens
        self.max_image_bytes = max_image_bytes
        self.model_revision = model_revision
        self.deployment_id = deployment_id
        self._api_key = api_key

    def cache_identity(self) -> dict:
        """Safe request configuration; no authentication token is serialized.

        model_revision is operator-supplied provenance. Pin the actual server
        revision separately: this client cannot prove which weights it loaded.
        """
        return {
            "backend": "openai-compatible",
            "adapter_version": 1,
            "base_url": self.base_url,
            "model": self.model,
            "model_revision": self.model_revision,
            "deployment_id": self.deployment_id,
            "prompt_sha256": hashlib.sha256(json.dumps(
                {"template": PROMPT_TEMPLATE, "labels": list(LABELS)},
                sort_keys=True, separators=(",", ":"),
            ).encode()).hexdigest(),
            "taxonomy": list(LABELS),
            "prompt_version": PROMPT_VERSION,
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }

    def annotate(self, record: dict, images_root: Path) -> dict:
        record = validate_record(record)
        path = resolve_image_path(images_root, record["image_path"])
        # A capped read also handles files that grow after the initial stat.
        with path.open("rb") as handle:
            image_bytes = handle.read(self.max_image_bytes + 1)
        if len(image_bytes) > self.max_image_bytes:
            raise ValueError("Image exceeds configured maximum size")
        if hashlib.sha256(image_bytes).hexdigest() != record["sha256"]:
            raise ValueError("Image content does not match manifest SHA256")
        if image_bytes.startswith(b"\xff\xd8\xff"):
            mime = "image/jpeg"
        elif image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            mime = "image/png"
        else:
            raise ValueError("Only JPEG and PNG images are supported")
        from PIL import Image
        import io
        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                image.verify()
            with Image.open(io.BytesIO(image_bytes)) as image:
                if image.size != (record["width"], record["height"]):
                    raise ValueError("Image dimensions do not match manifest")
                if image.getexif().get(274, 1) != 1:
                    raise ValueError("EXIF-oriented images require explicit preprocessing")
        except (OSError, SyntaxError, Image.DecompressionBombError):
            raise ValueError("Invalid image file") from None
        prompt = PROMPT_TEMPLATE.format(
            width=record["width"], height=record["height"], labels=", ".join(LABELS),
        )
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {
                    "url": f"data:{mime};base64,{base64.b64encode(image_bytes).decode('ascii')}"}},
                {"type": "text", "text": prompt},
            ]}],
        }
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload, allow_nan=False).encode(), headers=headers, method="POST",
        )
        try:
            with build_opener(_NoRedirect()).open(request, timeout=self.timeout) as response:
                raw = response.read(2 * 1024 * 1024 + 1)
            if len(raw) > 2 * 1024 * 1024:
                raise ProviderError("invalid_response", "Upstream response exceeds 2 MiB")
        except HTTPError as exc:
            exc.close()
            raise ProviderError("http_error", f"Upstream HTTP status {exc.code}") from None
        except (URLError, TimeoutError, OSError):
            raise ProviderError("connection_error", "Upstream request failed or timed out") from None
        try:
            response_data: Any = json.loads(raw)
            choice = response_data["choices"][0]
            if choice.get("finish_reason") not in {None, "stop"}:
                raise ProviderError("incomplete_output", "Upstream generation did not finish normally")
            objects = _parse_objects(
                choice["message"]["content"], record["width"], record["height"],
            )
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            raise ProviderError("invalid_response", "Invalid upstream chat response") from None
        return {
            "id": record["id"],
            "objects": objects,
            "provenance": {
                **self.cache_identity(),
                "input_sha256": record["sha256"],
                "effective_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "coordinate_space": "absolute_pixels_xyxy",
                "label_status": "machine_proposed_unreviewed",
            },
        }
