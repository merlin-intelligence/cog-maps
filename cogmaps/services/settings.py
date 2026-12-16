"""User-selectable runtime settings (LLM provider and model, embedding device).

Framework-independent: the Streamlit sidebar and the web API settings both
build an :class:`LLMSettings` from the user's choices and hand it to the core.
"""
from __future__ import annotations

import functools
import logging
from dataclasses import dataclass, replace

import requests

from cogmaps import config
from cogmaps.services.cache import ttl_cache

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


@functools.cache
def detect_devices() -> list[str]:
    """Embedding devices available on this machine, best first (``cpu`` always last).

    Cached: importing torch is slow, and the hardware doesn't change while the process runs.
    """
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


@ttl_cache(ttl=30)
def installed_ollama_models(host: str) -> list[str]:
    """:func:`list_ollama_models`, cached briefly: settings pages ask for it on every load."""
    return list_ollama_models(host)


@dataclass(frozen=True)
class UserSettings:
    """What a user picks for their session: LLM, embedding device and (admins) Qdrant endpoint."""

    llm_provider: str
    llm_model: str
    device: str
    qdrant_host: str
    qdrant_port: int


def models_for(provider: str) -> list[str]:
    """The models a user can pick for ``provider`` (Ollama: those installed, else ``OLLAMA_MODELS``)."""
    if provider == "scaleway":
        return list(config.SCALEWAY_MODELS)
    if provider == "mistral":
        return list(config.MISTRAL_MODELS)
    if provider == "ollama":
        return installed_ollama_models(config.ollama_host()) or config.ollama_models()
    return []


def provider_ready(provider: str) -> bool:
    """Whether ``provider`` can answer: its API key is set, or (Ollama) its server is up."""
    if provider == "scaleway":
        return bool(config.scaleway_api_key())
    if provider == "mistral":
        return bool(config.mistral_api_key())
    if provider == "ollama":
        return bool(installed_ollama_models(config.ollama_host()))
    return False


def default_user_settings() -> UserSettings:
    provider = config.llm_provider()
    if provider not in PROVIDERS:
        provider = config.DEFAULT_LLM_PROVIDER
    models = models_for(provider)
    return UserSettings(
        llm_provider=provider,
        llm_model=models[0] if models else "",
        device=detect_devices()[0],
        qdrant_host=config.qdrant_host(),
        qdrant_port=config.qdrant_port(),
    )


class SettingsError(ValueError):
    """A settings change was refused; the message is safe to show to the user."""


def update_user_settings(
    current: UserSettings,
    *,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    device: str | None = None,
    qdrant_host: str | None = None,
    qdrant_port: int | None = None,
    can_change_qdrant: bool = False,
) -> UserSettings:
    """``current`` with the given changes, validated. Raises ``SettingsError``.

    Changing the provider without a model picks that provider's first model.
    Only admins may change the Qdrant endpoint: letting anyone point the server
    at an arbitrary host/port is an SSRF vector.
    """
    changes: dict = {}
    if llm_provider is not None and llm_provider != current.llm_provider:
        if llm_provider not in PROVIDERS:
            raise SettingsError(f"Unknown LLM provider: {llm_provider}.")
        changes["llm_provider"] = llm_provider
        if llm_model is None:
            models = models_for(llm_provider)
            changes["llm_model"] = models[0] if models else ""
    if llm_model is not None:
        provider = changes.get("llm_provider", current.llm_provider)
        if llm_model not in models_for(provider):
            raise SettingsError(f"{llm_model} is not available for {provider_label(provider)}.")
        changes["llm_model"] = llm_model
    if device is not None:
        if device not in detect_devices():
            raise SettingsError(f"Device {device} is not available on this server.")
        changes["device"] = device
    if qdrant_host is not None or qdrant_port is not None:
        if not can_change_qdrant:
            raise SettingsError("Only administrators can change the Qdrant endpoint.")
        if qdrant_host is not None:
            host = qdrant_host.strip()
            if not host or any(c in host for c in "/?#@ "):
                raise SettingsError("Enter a host name or IP address, without scheme or path.")
            changes["qdrant_host"] = host
        if qdrant_port is not None:
            if not 1 <= qdrant_port <= 65535:
                raise SettingsError("The Qdrant port must be between 1 and 65535.")
            changes["qdrant_port"] = qdrant_port
    return replace(current, **changes)


def llm_settings_for(settings: UserSettings) -> LLMSettings:
    """The core's view of a user's LLM choice, with the server's credentials."""
    return LLMSettings(
        provider=settings.llm_provider,
        model=settings.llm_model,
        scaleway_api_key=config.scaleway_api_key(),
        mistral_api_key=config.mistral_api_key(),
        ollama_host=config.ollama_host(),
    )
