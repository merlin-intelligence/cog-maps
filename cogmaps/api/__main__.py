"""``python -m cogmaps.api`` (or ``cogmaps-web``): serve the web app with uvicorn.

Always one worker: sessions, job queues and the embedding model live in the process.
Listens on ``COGMAPS_HOST``:``COGMAPS_PORT`` (default 127.0.0.1:8000); put a
reverse proxy with HTTPS in front of it in production.
"""
from __future__ import annotations

import argparse

import uvicorn

from cogmaps.config import web_host, web_port


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the CogMaps web app.")
    parser.add_argument("--host", default=web_host())
    parser.add_argument("--port", type=int, default=web_port())
    parser.add_argument("--reload", action="store_true", help="restart on code changes (development)")
    args = parser.parse_args()
    uvicorn.run(
        "cogmaps.api.app:app",
        host=args.host,
        port=args.port,
        workers=1,
        reload=args.reload,
        reload_dirs=["cogmaps"] if args.reload else None,
        proxy_headers=True,
    )


if __name__ == "__main__":
    main()
