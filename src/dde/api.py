"""Optional FastAPI facade over the model provider; use on a trusted network."""

from __future__ import annotations

import hmac
import os
from pathlib import Path

from dde.providers import OpenAIAnnotationProvider, ProviderError


def create_app():
    """Create with ``uvicorn dde.api:create_app --factory --host 127.0.0.1``.

    POST /annotate accepts one canonical manifest record. Images must already
    exist under the server's DDE_IMAGES_ROOT; callers cannot select another root.
    """
    try:
        from fastapi import Body, FastAPI, Header, HTTPException
    except ImportError as exc:
        raise RuntimeError("Install driving-data-engine[api] to run the API") from exc

    root = Path(os.environ.get("DDE_IMAGES_ROOT", "data/images")).resolve()
    if not root.is_dir():
        raise ValueError("DDE_IMAGES_ROOT must be an existing image directory")
    token = os.environ.get("DDE_API_TOKEN")
    provider = OpenAIAnnotationProvider(
        os.environ.get("DDE_BASE_URL", "http://127.0.0.1:8000/v1"),
        os.environ.get("DDE_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct"),
        api_key=os.environ.get("DDE_UPSTREAM_API_KEY"),
        model_revision=os.environ.get("DDE_MODEL_REVISION"),
        deployment_id=os.environ.get("DDE_DEPLOYMENT_ID"),
    )
    app = FastAPI(title="Driving Data Engine", version="0.1.0")

    @app.get("/health")
    def health():
        return {"status": "alive", "upstream_readiness": "not_checked"}

    @app.post("/annotate")
    def annotate(record: dict = Body(...), authorization: str | None = Header(default=None)):
        if token and not hmac.compare_digest(
            (authorization or "").encode("utf-8"), f"Bearer {token}".encode("utf-8"),
        ):
            raise HTTPException(status_code=401, detail="Invalid API token")
        try:
            return provider.annotate(record, root)
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail={"error_category": exc.category}) from None
        except (ValueError, OSError, TypeError, KeyError):
            raise HTTPException(status_code=422, detail="Invalid record or unavailable image") from None

    return app
