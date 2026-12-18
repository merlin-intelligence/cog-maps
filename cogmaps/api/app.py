"""The CogMaps web app: the JSON API under ``/api`` and the React front end at ``/``.

Run with ``python -m cogmaps.api`` (one worker: sessions, job queues and the
embedding model live in this process).
"""
from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

from cogmaps.api.errors import error_body, install_error_handlers
from cogmaps.api.routers import (
    ask,
    auth,
    building,
    collections,
    corpus,
    graphs,
    ingest,
    ontologies,
    seeds,
    settings,
)
from cogmaps.api.schemas import Health
from cogmaps.api.sessions import SessionStore
from cogmaps.config import FRONTEND_DIST_DIR
from cogmaps.services.resources import get_embedder, load_nlp
from cogmaps.services.settings import default_user_settings, detect_devices

logger = logging.getLogger(__name__)

# The front end is a static bundle served from this origin: everything it loads comes
# from 'self'. Inline styles are allowed for the positioning styles Radix components set.
_CONTENT_SECURITY_POLICY = "; ".join([
    "default-src 'self'",
    "script-src 'self'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self'",
    "connect-src 'self'",
    "frame-src 'self'",
    "frame-ancestors 'self'",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
])


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        if request.url.path.startswith("/api/"):
            # API responses are per-user: never cached by the browser or a proxy.
            response.headers.setdefault("Cache-Control", "no-store")
        else:
            response.headers.setdefault("Content-Security-Policy", _CONTENT_SECURITY_POLICY)
        return response


@asynccontextmanager
async def _lifespan(_: FastAPI):
    # Importing torch takes long on a cold disk: do it in the background, so the
    # first settings request doesn't wait for it.
    threading.Thread(target=detect_devices, name="detect-devices", daemon=True).start()
    # Same for the models a first question needs: minutes on a cold disk otherwise.
    threading.Thread(target=_warm_up_models, name="warm-up-models", daemon=True).start()
    yield


def _warm_up_models() -> None:
    try:
        get_embedder(default_user_settings().device)
        load_nlp()
    except Exception:
        # Not fatal: the first question loads them, and reports the error if it persists.
        logger.warning("Could not load the models in advance", exc_info=True)


def _mount_frontend(app: FastAPI, dist: Path) -> None:
    """Serve the built front end, with every non-API path falling back to index.html."""
    index = dist / "index.html"
    if (dist / "assets").is_dir():
        # Hashed file names: safe to cache forever.
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> Response:
        if path == "api" or path.startswith("api/"):
            return JSONResponse(error_body("not_found", "Not found."), 404)
        candidate = (dist / path).resolve()
        if path and candidate.is_file() and candidate.is_relative_to(dist.resolve()):
            return FileResponse(candidate)
        if index.is_file():
            # Not cached: a new deployment must be picked up on the next load.
            return FileResponse(index, headers={"Cache-Control": "no-cache"})
        return JSONResponse(
            error_body("frontend_not_built", "The front end isn't built: run `npm run build` in frontend/."),
            404,
        )


def create_app(*, frontend_dist: Path = FRONTEND_DIST_DIR) -> FastAPI:
    app = FastAPI(
        title="CogMaps API",
        version="1.0.0",
        lifespan=_lifespan,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.sessions = SessionStore()
    install_error_handlers(app)
    app.add_middleware(SecurityHeadersMiddleware)

    api = APIRouter(prefix="/api")

    @api.get("/health", response_model=Health, tags=["status"])
    def health() -> Health:
        return Health(status="ok")

    api.include_router(auth.router)
    api.include_router(settings.router)
    api.include_router(collections.router)
    api.include_router(ask.router)
    api.include_router(graphs.router)
    api.include_router(corpus.router)
    api.include_router(ingest.router)
    api.include_router(ontologies.router)
    api.include_router(seeds.router)
    api.include_router(building.router)
    app.include_router(api)

    _mount_frontend(app, frontend_dist)
    return app


app = create_app()
