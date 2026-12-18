"""Single source of truth for constants and env-based secrets.

All other modules read from here instead of redefining their own constants.
Secrets (SCALEWAY_API_KEY, ...) are read from the environment (and ``.env``) through
:func:`secret` — never hard-coded. A legacy ``.streamlit/secrets.toml`` is still read
as a fallback while deployments move their secrets to ``.env``.
"""
from __future__ import annotations

import functools
import logging
import os
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: no stdlib TOML reader
    tomllib = None

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv(override=False)


# ── Embedding ──
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-base"
EMBEDDING_DIM_DEFAULT = 768

# ── Chunking ──
BATCH_SIZE = 100
# Formats handled by the ChunkNorris pipeline: each is parsed to markdown then chunked.
# PDF via PdfParser, DOCX via DocxParser, XLSX via ExcelParser, CSV via CSVParser,
# PPTX via MarkItDown, TXT/MD treated as markdown.
CHUNKNORRIS_EXTENSIONS = (".pdf", ".docx", ".xlsx", ".csv", ".pptx", ".txt", ".md")
# Formats we recognise but do not ingest yet — reported with a "not supported" notice.
UNSUPPORTED_EXTENSIONS = (".json",)
# Global toggle for OCR (Tesseract).
ENABLE_OCR = os.getenv("ENABLE_OCR", "false").lower() == "true"

# ── Graph exploration ──
MAX_CHUNKS = 100
MAX_CHUNKS_FOR_CONTEXT = 30
# eigenmind Supported Diversity: number of chunks picked, and the MILP time
# limit in seconds. explore() runs on every Chat question, so the limit is kept
# well below eigenmind's 10 s default; on timeout the solver still returns its
# best feasible selection.
DIVERSITY_BUDGET = 10
DIVERSITY_TIME_LIMIT = 2.0
NEIGHBORS_TO_FETCH = 5

# ── Chat-page LLM backend ──
# Rough char-based cap on the retrieved context sent to the LLM (~4 chars/token) —
# with sliders allowing up to 40 chunks, an unbounded context can exceed the
# model's context window and fail outright instead of degrading gracefully.
MAX_CONTEXT_CHARS = 60_000
# The /ask/ page can answer either through the Scaleway Generative APIs cloud
# API or a local Ollama server. The provider is selected with the LLM_PROVIDER
# env var.
DEFAULT_LLM_PROVIDER = "scaleway"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
# 2026-11-06: Scaleway's Generative APIs - Serverless catalog uses bare model
# ids (no "org/" prefix, unlike Nebius) — verified against
# https://www.scaleway.com/en/docs/generative-apis/reference-content/supported-models/
# and cross-checked against the EOL table on that same page (deprecated/EOL
# models are dropped from this list). Re-verify there if a model here starts
# failing with a 422 "MODEL NOT FOUND" — Scaleway deprecates models on a
# rolling schedule.
SCALEWAY_MODELS = (
    "glm-5.3",
    "qwen3.8-27b",
    "qwen3-235b-a22b-instruct-2507",
    "deepseek-v4.1-flash-1017",
    "qwen3.5-397b-a17b",
    "qwen3.6-35b-a3b",
    "mistral-medium-3.5-128b",
    "gemma-4-26b-a4b-it",
    "gpt-oss-120b",
)

# Mistral AI API (https://api.mistral.ai/v1/chat/completions, MISTRAL_API_KEY)
MISTRAL_MODELS = (
    "mistral-large-4",
)

# ── Ontology-building page (/build ontology/) ──
# Models offered for the OLAF tool-calling agent loop (Scaleway bare ids +
# provider-prefixed external endpoints such as "mistral/mistral-large-4").
# A distinct (not aliased) tuple from SCALEWAY_MODELS: every entry here must
# support function/tool calling through the Chat Completions API specifically
# — unlike the rest of SCALEWAY_MODELS, "gpt-oss-120b" is excluded because
# Scaleway's docs call out that its tool-calling only works through their
# Responses API, not Chat Completions (which is what litellm/this agent use).
ONTOLOGY_TOOLCALL_MODELS = (
    "glm-5.3",
    "mistral/mistral-large-4",
    "qwen3.8-27b",
    "qwen3-235b-a22b-instruct-2507",
    "deepseek-v4.1-flash-1017",
    "qwen3.5-397b-a17b",
    "qwen3.6-35b-a3b",
    "mistral-medium-3.5-128b",
    "gemma-4-26b-a4b-it",
)
DEFAULT_DOMAIN_DISCOVERY_MODEL = "qwen3.8-27b"
DOMAIN_PROFILES_DIR = os.path.join("user_data", "ontology", "domain_profiles")
DEFAULT_OXIGRAPH_URL = "http://localhost:7878"

# ── Visualization ──
# Matches the app's own light/cream theme (cogmaps/ui/styles.py's :root
# palette) instead of pyvis's black-background default, so the graph tabs
# don't look like a foreign embed inside an otherwise light UI.
GRAPH_BG_COLOR = "#faf6f0"
GRAPH_TEXT_COLOR = "#2a1f18"
GRAPH_EDGE_COLOR = "#8a6a50"
# Distinct from every METHOD_COLORS hue (esp. spectral_attention's amber-brown, which
# GRAPH_EDGE_COLOR's brown would be confused with) so edges never read as
# "another node" of one of the three method categories.
GRAPH_METHODS_EDGE_COLOR = "#a82020"
GRAPH_PROMPT_TEXT_COLOR = "#fff8f4"
PROMPT_NODE_COLOR = "#c44a28"
NODE_BASE_SIZE = 10
NODE_SIZE_MULTIPLIER = 3
DOCUMENT_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]
# Drawn from the app's brand palette (cogmaps/ui/styles.py), matching the
# spectral_attention/semantic_bridge/supported_diversity badge hues.
METHOD_COLORS = {
    "spectral_attention":  "#9a6010",
    "semantic_bridge":     "#2e6b3a",
    "supported_diversity": "#4a7fa8",
}

# ── Paths ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
USER_DATA_DIR = PROJECT_ROOT / "user_data"
DOWNLOADED_CORPUS_DIR = PROJECT_ROOT / "downloaded_corpus"
TEMP_GRAPH_OUTPUTS = PROJECT_ROOT / "temp_graph_outputs"


def _int_env(name: str, default: int) -> int:
    """Read an int env var, falling back to ``default`` if unset, blank, or invalid.

    ``int(os.getenv(name, str(default)))`` looks equivalent but isn't: the
    fallback there only kicks in when the var is entirely *absent* — a var
    present but set to an empty string (e.g. a `.env.example` placeholder like
    ``MAX_ANALYSIS_DOCUMENTS=`` copied as-is into `.env`) still reaches
    ``int("")`` and raises.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logging.getLogger(__name__).warning(
            "Invalid value %r for %s — falling back to %d", raw, name, default
        )
        return default


# Where Streamlit reads its secrets: the user-level file, overridden by the
# project-level one. Read here as plain TOML so no front end needs Streamlit.
_LEGACY_SECRETS_PATHS = (
    Path.home() / ".streamlit" / "secrets.toml",
    Path(".streamlit") / "secrets.toml",
)


@functools.cache
def _legacy_secrets() -> dict[str, Any]:
    """Values from a legacy ``.streamlit/secrets.toml``, if any (deprecated)."""
    merged: dict[str, Any] = {}
    for path in _LEGACY_SECRETS_PATHS:
        if not path.is_file():
            continue
        if tomllib is None:
            logging.getLogger(__name__).warning(
                "Ignoring %s: reading it needs Python 3.11+. Move its values to .env.", path
            )
            continue
        try:
            with open(path, "rb") as f:
                merged.update(tomllib.load(f))
        except (OSError, tomllib.TOMLDecodeError) as e:
            logging.getLogger(__name__).warning("Could not read %s: %s", path, e)
            continue
        logging.getLogger(__name__).warning(
            "Reading secrets from %s, which is deprecated: move them to .env "
            "(environment variables take precedence).", path
        )
    return merged


def secret(name: str) -> str:
    """A secret from the environment, else from a legacy secrets.toml, else ``""``."""
    value = os.getenv(name, "").strip()
    if value:
        return value
    legacy = _legacy_secrets().get(name)
    if isinstance(legacy, (str, int, float)) and not isinstance(legacy, bool):
        return str(legacy).strip()
    return ""


def legacy_secret_table(name: str) -> dict[str, Any]:
    """A TOML table (e.g. ``[USERS]``) from a legacy secrets.toml, or ``{}``."""
    table = _legacy_secrets().get(name)
    return dict(table) if isinstance(table, dict) else {}


def qdrant_host() -> str:
    return os.getenv("QDRANT_HOST", "").strip() or "localhost"


def qdrant_port() -> int:
    return _int_env("QDRANT_PORT", 6333)


def qdrant_api_key() -> str | None:
    """Qdrant API key from env, or None if the instance has no auth configured."""
    return os.getenv("QDRANT_API_KEY", "").strip() or None


def oxigraph_url() -> str:
    """Base URL of the Oxigraph RDF triplestore backing /build ontology/."""
    return os.getenv("OXIGRAPH_URL", "").strip() or DEFAULT_OXIGRAPH_URL


def max_analysis_documents() -> int:
    """Cap on distinct documents loaded for the /analyze corpus/ page.

    Reconstructing full text + embedding for every document in a collection —
    needed for wordcloud/clustering/similarity — can exhaust memory on the
    shared Streamlit process for a very large corpus. Above this cap, a
    deterministic random sample is analyzed instead (see
    ``QdrantStore.all_documents``). Override via the ``MAX_ANALYSIS_DOCUMENTS``
    env var.
    """
    return _int_env("MAX_ANALYSIS_DOCUMENTS", 3000)


def max_upload_mb() -> int:
    """Cap on one upload to /enrich corpus/, all files together, in MB
    (``MAX_UPLOAD_MB``, default 500). Larger corpora: upload in several goes, or
    (admins) ingest a server folder."""
    return max(_int_env("MAX_UPLOAD_MB", 500), 1)


def chat_max_tokens() -> int:
    """Token budget for one LLM reply (``CHAT_MAX_TOKENS``, default 8192).

    Used by the /ask/ answers from Scaleway, the ontology editing chat and each
    turn of the ontology build agent.

    Reasoning models spend part of it thinking before they answer, so a low
    cap truncates long answers or leaves no room for the answer at all.
    """
    return _int_env("CHAT_MAX_TOKENS", 8192)


def scaleway_api_key() -> str:
    """Scaleway Generative APIs key (or empty string if not set)."""
    return secret("SCALEWAY_API_KEY")


def mistral_api_key() -> str:
    """Mistral AI API key (or empty string if not set)."""
    return secret("MISTRAL_API_KEY")


def mistral_api_base() -> str | None:
    """Optional Mistral API base URL override from ``MISTRAL_API_BASE_URL``.

    Accepts either the base URL (``https://api.mistral.ai/v1``) or the full
    completions endpoint (``https://api.mistral.ai/v1/chat/completions``) —
    the trailing ``/chat/completions`` is stripped for LiteLLM. Returns None
    when unset so LiteLLM uses its built-in ``https://api.mistral.ai/v1``.
    """
    return normalize_api_base(os.getenv("MISTRAL_API_BASE_URL", ""))


def normalize_api_base(raw: str | None) -> str | None:
    """Strip whitespace, trailing slashes and a trailing ``/chat/completions`` (None when empty)."""
    raw = (raw or "").strip().rstrip("/")
    if raw.endswith("/chat/completions"):
        raw = raw[: -len("/chat/completions")]
    return raw or None


def model_provider(model: str) -> str:
    """Provider id for a model name: ``'mistral'`` for ``mistral/...``, else ``'scaleway'``."""
    if model.startswith("mistral/"):
        return "mistral"
    return "scaleway"


def litellm_model_name(model: str) -> str:
    """Ensure ``model`` carries its LiteLLM provider prefix (defaults to ``scaleway/``)."""
    return model if "/" in model else f"scaleway/{model}"


def api_key_for_model(model: str) -> str:
    """Return the configured API key for ``model``'s provider."""
    if model_provider(model) == "mistral":
        return mistral_api_key()
    return scaleway_api_key()


def api_base_for_model(model: str) -> str | None:
    """Return an optional ``api_base`` override for ``model``'s provider."""
    if model_provider(model) == "mistral":
        return mistral_api_base()
    return None


def provider_completion_kwargs(model: str, api_key: str) -> dict:
    """Provider routing kwargs (``model``, ``api_key``, optional ``api_base``/``top_p``) for LiteLLM.

    Mistral's ``mistral-large-4`` defaults ``top_p`` below 1 server-side and rejects
    ``temperature=0`` (greedy sampling) with HTTP 400 code 3054 unless ``top_p=1.0``
    is passed explicitly.
    """
    kwargs: dict = {
        "model": litellm_model_name(model),
        "api_key": api_key,
    }
    if model_provider(model) == "mistral":
        kwargs["top_p"] = 1.0
    if api_base := api_base_for_model(model):
        kwargs["api_base"] = api_base
    return kwargs


def langfuse_enabled() -> bool:
    """LLM tracing to Langfuse is on when both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set.

    LANGFUSE_HOST selects the instance (e.g. https://cloud.langfuse.com for the EU
    cloud) — litellm falls back to the US cloud when it is unset.
    """
    return bool(
        os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
        and os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    )


def domain_discovery_model() -> str:
    """Model used for domain discovery synthesis (fast, high throughput)."""
    return os.getenv("DOMAIN_DISCOVERY_MODEL", DEFAULT_DOMAIN_DISCOVERY_MODEL).strip() or DEFAULT_DOMAIN_DISCOVERY_MODEL


def domain_profiles_dir() -> str:
    """Directory where cached domain blueprint profiles are persisted."""
    return os.getenv("DOMAIN_PROFILES_DIR", DOMAIN_PROFILES_DIR).strip() or DOMAIN_PROFILES_DIR


def llm_provider() -> str:
    """Active LLM backend for the Chat page: 'ollama' (local) or 'scaleway' (cloud).

    Defaults to 'scaleway' so the original cloud behaviour is preserved when unset.
    """
    return os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER).strip().lower() or DEFAULT_LLM_PROVIDER


def ollama_host() -> str:
    """Base URL of the local Ollama server (e.g. http://localhost:11434)."""
    return os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST).strip() or DEFAULT_OLLAMA_HOST


def ollama_models() -> list[str]:
    """Optional comma-separated fallback model list (e.g. 'qwen2.5:7b,llama3.1').

    Used only when the Ollama server cannot be queried for its installed models.
    """
    raw = os.getenv("OLLAMA_MODELS", "").strip()
    return [m.strip() for m in raw.split(",") if m.strip()]


def sharepoint_credentials() -> tuple[str, str]:
    """SharePoint OAuth ``(client_id, client_secret)`` (empty strings if not set)."""
    return secret("SHAREPOINT_CLIENT_ID"), secret("SHAREPOINT_CLIENT_SECRET")


def ocr_available() -> bool:
    """OCR (ChunkNorris via PyMuPDF + Tesseract) is available when TESSDATA_PREFIX is set.

    PyMuPDF uses the integrated Tesseract engine and locates its ``*.traineddata`` files
    through this env var — no extra Python OCR packages are needed.
    """
    if not ENABLE_OCR:
        return False
    prefix = os.environ.get("TESSDATA_PREFIX")
    if not prefix:
        return False
    # ChunkNorris/PyMuPDF expects TESSDATA_PREFIX to point directly to the folder
    # containing .traineddata files. Some systems set it to the parent.
    if os.path.isdir(os.path.join(prefix, "tessdata")):
        os.environ["TESSDATA_PREFIX"] = os.path.join(prefix, "tessdata")
    return True


def get_ocr_languages() -> str:
    """Return a string of available Tesseract languages (e.g. 'eng+fra').

    Defaults to 'eng' if TESSDATA_PREFIX is not set or no data files are found.
    """
    if not ocr_available():
        return "eng"

    tessdata_dir = os.environ["TESSDATA_PREFIX"]
    try:
        langs = [f.split(".")[0] for f in os.listdir(tessdata_dir) if f.endswith(".traineddata")]
        # Exclude 'osd' (Orientation and Script Detection) which is not a language
        langs = [lang for lang in langs if lang != "osd"]
        return "+".join(sorted(langs)) if langs else "eng"
    except Exception:
        return "eng"


# ── Web app (cogmaps.api) ──

FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def dev_mode() -> bool:
    """``COGMAPS_DEV=1``: local development conveniences.

    Allows open access when no account is configured (otherwise the app refuses
    to serve anyone) and plain-HTTP session cookies. Never set it in production.
    """
    return _bool_env("COGMAPS_DEV", False)


def cookie_secure() -> bool:
    """Whether the session cookie is HTTPS-only (``COGMAPS_COOKIE_SECURE``; default: not in dev mode)."""
    return _bool_env("COGMAPS_COOKIE_SECURE", not dev_mode())


def web_host() -> str:
    return os.getenv("COGMAPS_HOST", "").strip() or "127.0.0.1"


def web_port() -> int:
    return _int_env("COGMAPS_PORT", 8000)
