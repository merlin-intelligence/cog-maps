"""User-selectable runtime settings (LLM provider and model, embedding device).

Framework-independent: the Streamlit sidebar and the future settings API both
build an :class:`LLMSettings` from the user's choices and hand it to the core.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import requests

logger = logging.getLogger(__name__)

PROVIDERS = ("scaleway", "mistral", "ollama")

_PROVIDER_LABELS = {
    "scaleway": "Scaleway",
    "mistral": "Mistral",
    "ollama": "Ollama",
}


@dataclass(frozen=True)
class LLMSettings:
    """Which chat LLM to call, and the credentials or host to reach it."""

    provider: str
    model: str
    scaleway_api_key: str = ""
    mistral_api_key: str = ""
    ollama_host: str = ""


def provider_label(provider: str) -> str:
    """Display name of an LLM provider id (e.g. ``"scaleway"`` → ``"Scaleway"``)."""
    return _PROVIDER_LABELS.get(provider, provider.capitalize())


def detect_devices() -> list[str]:
    """Embedding devices available on this machine, best first (``cpu`` always last)."""
    import torch

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.insert(0, "cuda")
    if torch.backends.mps.is_available():
        devices.insert(0, "mps")
    return devices


def list_ollama_models(host: str) -> list[str]:
    """Return the models installed on an Ollama server.

    Queries ``GET /api/tags``. Returns an empty list if the server is unreachable
    (which callers treat as "Ollama offline").
    """
    try:
        resp = requests.get(f"{host.rstrip('/')}/api/tags", timeout=2)
        resp.raise_for_status()
        models = sorted(m["name"] for m in resp.json().get("models", []))
        logger.debug("Ollama models at %s: %s", host, models)
        return models
    except (requests.RequestException, ValueError, KeyError) as e:
        logger.warning("Ollama unreachable at %s: %s", host, e)
        return []
