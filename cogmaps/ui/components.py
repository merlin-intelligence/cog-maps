"""Reusable Streamlit components: sidebar, LLM impacts footer and small UI helpers.

Shared resources and cached backend reads live in :mod:`cogmaps.services`;
they are re-exported here so the pages keep their imports.
"""
from __future__ import annotations

import html
import logging
from dataclasses import dataclass

import streamlit as st

from cogmaps.auth import users
from cogmaps.config import (
    MISTRAL_MODELS,
    SCALEWAY_MODELS,
    llm_provider,
    ollama_host,
    ollama_models,
    qdrant_host,
    qdrant_port,
)
from cogmaps.config import mistral_api_key as env_mistral_key
from cogmaps.config import scaleway_api_key as env_scaleway_key
from cogmaps.core.llm_impacts import LLMCallImpact
from cogmaps.services.backend import (  # noqa: F401  (re-exported for the pages)
    clear_collection_caches,
    clear_oxigraph_caches,
    collection_documents,
    collection_filenames,
    oxigraph_graphs,
    oxigraph_reachable,
    oxigraph_seeds,
    qdrant_reachable,
)
from cogmaps.services.resources import (  # noqa: F401  (re-exported for the pages)
    get_embedder,
    load_nlp,
    ontology_job_store,
)
from cogmaps.services.settings import (  # noqa: F401  (re-exported for the pages)
    LLMSettings,
    detect_devices,
    list_ollama_models,
    provider_label,
)
from cogmaps.ui.auth import UserDBError, current_user, is_admin, logout

logger = logging.getLogger(__name__)


@dataclass
class SidebarState:
    qdrant_host: str
    qdrant_port: int
    is_connected: bool
    selected_device: str
    llm_provider: str
    llm_model: str
    scaleway_api_key: str
    ollama_host: str
    llm_ready: bool
    mistral_api_key: str = ""

    @property
    def llm(self) -> LLMSettings:
        """The LLM selection, as the core expects it."""
        return LLMSettings(
            provider=self.llm_provider,
            model=self.llm_model,
            scaleway_api_key=self.scaleway_api_key,
            mistral_api_key=self.mistral_api_key,
            ollama_host=self.ollama_host,
        )


def _render_llm_settings() -> tuple[str, str, str, str, str, bool]:
    """Render the 'llm settings' sidebar block for the active provider.

    Returns ``(provider, model, scaleway_api_key, mistral_api_key, ollama_host_url, llm_ready)``.
    """
    st.markdown(
        '<p style="font-family:\'DM Mono\',monospace;font-size:0.68rem;'
        'letter-spacing:0.15em;color:#8a6a50;text-transform:uppercase;'
        'margin-bottom:0.8rem">🤖 llm settings</p>',
        unsafe_allow_html=True,
    )

    scaleway_key = env_scaleway_key()
    mistral_key = env_mistral_key()

    providers = ["scaleway", "mistral", "ollama"]
    labels = {
        "scaleway": "Scaleway (cloud)",
        "mistral": "Mistral (cloud)",
        "ollama": "Ollama (local)",
    }
    default_provider = llm_provider()
    provider = st.radio(
        "backend",
        providers,
        index=providers.index(default_provider) if default_provider in providers else 0,
        format_func=lambda p: labels[p],
        horizontal=True,
        help="Where /ask/ generates answers. LLM_PROVIDER sets the initial choice.",
    )

    if provider == "ollama":
        host_url = ollama_host()
        installed = list_ollama_models(host_url)
        cls, txt = ("online", "ollama online") if installed else ("offline", "ollama offline")
        st.markdown(f'<div class="status-pill {cls}">{txt}</div>', unsafe_allow_html=True)

        options = installed or ollama_models()
        if options:
            model = st.selectbox(
                "model", options,
                help="Local Ollama model used in the Chat page.",
            )
        else:
            model = ""
            st.caption("No models found. Pull one first, e.g. `ollama pull qwen2.5:7b`.")
        ready = bool(installed) and bool(model)
        st.markdown(
            '<p style="font-family:\'DM Mono\',monospace;font-size:0.6rem;'
            'color:#8a6a50;text-align:center;margin-top:-0.5rem">Powered by Ollama (local)</p>',
            unsafe_allow_html=True,
        )
        return provider, model, scaleway_key, mistral_key, host_url, ready

    if provider == "mistral":
        model = st.selectbox(
            "model",
            MISTRAL_MODELS,
            format_func=lambda x: x.split("/")[-1],
            help="Mistral AI model used in the Chat page (api.mistral.ai).",
        )
        st.markdown(
            '<p style="font-family:\'DM Mono\',monospace;font-size:0.6rem;'
            'color:#8a6a50;text-align:center;margin-top:-0.5rem">Powered by Mistral AI</p>',
            unsafe_allow_html=True,
        )
        return provider, model, scaleway_key, mistral_key, ollama_host(), bool(mistral_key)

    # Default provider: Scaleway Generative APIs cloud
    model = st.selectbox(
        "model",
        SCALEWAY_MODELS,
        format_func=lambda x: x.split("/")[-1],
        help="Model used in the Chat page.",
    )
    st.markdown(
        '<p style="font-family:\'DM Mono\',monospace;font-size:0.6rem;'
        'color:#8a6a50;text-align:center;margin-top:-0.5rem">Powered by Scaleway</p>',
        unsafe_allow_html=True,
    )
    return provider, model, scaleway_key, mistral_key, ollama_host(), bool(scaleway_key)


def render_sidebar() -> SidebarState:
    """Render the shared sidebar (host/port, device, LLM model, profile) and return its state."""
    with st.sidebar:
        st.markdown(
            '<p style="font-family:\'DM Mono\',monospace;font-size:0.68rem;'
            'letter-spacing:0.15em;color:#8a6a50;text-transform:uppercase;'
            'margin-bottom:1.2rem">⬡ navigation</p>',
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown(
            '<p style="font-family:\'DM Mono\',monospace;font-size:0.68rem;'
            'letter-spacing:0.15em;color:#8a6a50;text-transform:uppercase;'
            'margin-bottom:0.8rem">⚙ corpus settings</p>',
            unsafe_allow_html=True,
        )

        # Letting any authenticated user point the server at an arbitrary
        # host/port is an SSRF vector — only admins can override the
        # env-configured Qdrant endpoint.
        if is_admin():
            host = st.text_input("host", qdrant_host())
            port = st.number_input("port", min_value=1, max_value=65535, value=qdrant_port())
        else:
            host = qdrant_host()
            port = qdrant_port()
            st.caption(f"qdrant: `{host}:{port}`")

        is_connected = qdrant_reachable(host, int(port))
        cls, txt = ("online", "qdrant online") if is_connected else ("offline", "qdrant offline")
        st.markdown(f'<div class="status-pill {cls}">{txt}</div>', unsafe_allow_html=True)

        st.markdown("---")
        device = st.selectbox("embedding device", detect_devices())

        st.markdown("---")
        provider, model, api_key, mistral_key, ollama_host_url, llm_ready = _render_llm_settings()

        st.markdown("---")
        user = current_user()
        st.markdown(
            f'<p style="font-family:\'DM Mono\',monospace;font-size:0.65rem;'
            f'color:var(--rust);text-align:center;text-transform:uppercase;">● USER: {html.escape(user)}</p>',
            unsafe_allow_html=True,
        )
        if st.button("sign out", use_container_width=True):
            logout()
            st.rerun()

        st.markdown(
            '<p style="font-family:\'DM Mono\',monospace; font-size:0.7rem; '
            'color:var(--text-muted); text-align:center; margin-top:1rem;">PROFILE SETTINGS</p>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            st.markdown(
                '<p style="font-family:\'DM Mono\',monospace; font-size:0.6rem; '
                'color:var(--text-muted); margin-bottom:0.5rem; text-align:center;">CHANGE PASSWORD</p>',
                unsafe_allow_html=True,
            )
            old_p = st.text_input("current password", type="password", key="cp_old",
                                  label_visibility="collapsed", placeholder="current password")
            new_p = st.text_input("new password", type="password", key="cp_new",
                                  label_visibility="collapsed", placeholder="new password")
            confirm_p = st.text_input("confirm new password", type="password", key="cp_confirm",
                                      label_visibility="collapsed", placeholder="confirm new password")
            if st.button("update password", use_container_width=True):
                try:
                    users.change_password(user, old_p, new_p, confirm_p)
                except users.PasswordChangeError as e:
                    st.error(str(e))
                except UserDBError as e:
                    st.error(f"Could not update password: {e}")
                else:
                    st.success("Password updated!")

        st.markdown(
            '<p style="font-family:\'DM Mono\',monospace;font-size:0.6rem;'
            'color:#a09080;text-align:center;margin-top:1rem;">© 2026 Merlin Intelligence</p>',
            unsafe_allow_html=True,
        )

    return SidebarState(
        qdrant_host=host,
        qdrant_port=int(port),
        is_connected=is_connected,
        selected_device=device,
        llm_provider=provider,
        llm_model=model,
        scaleway_api_key=api_key,
        ollama_host=ollama_host_url,
        llm_ready=llm_ready,
        mistral_api_key=mistral_key,
    )


def empty_state(icon: str, message: str) -> None:
    st.markdown(
        f'<div class="empty-state"><span class="icon">{icon}</span>{message}</div>',
        unsafe_allow_html=True,
    )


def section_header(title: str, tag: str) -> None:
    st.markdown(
        f'<div class="section-header"><span class="title">{title}</span>'
        f'<span class="tag">→ {tag}</span></div>',
        unsafe_allow_html=True,
    )


def info_box(html: str) -> None:
    st.markdown(f'<div class="info-box">{html}</div>', unsafe_allow_html=True)


def metric_card(label: str, value: str, sub: str = "", *, value_style: str = "") -> str:
    """Return the HTML for a metric card. Pair with ``st.markdown(..., unsafe_allow_html=True)``."""
    style_attr = f' style="{value_style}"' if value_style else ""
    return (
        f'<div class="metric-card"><div class="label">{label}</div>'
        f'<div class="value"{style_attr}>{value}</div>'
        f'<div class="sub">{sub}</div></div>'
    )


def session_llm_calls(page_key: str) -> list[LLMCallImpact]:
    """This session's LLM requests on ``page_key`` — pass ``.append`` to ``record_llm_impacts``."""
    return st.session_state.setdefault(f"llm_impacts_{page_key}", [])


def _fmt(value: float | None, scale: float, unit: str) -> str:
    return "—" if value is None else f"{value * scale:.3g} {unit}"


def render_llm_impacts_footer(calls: list[LLMCallImpact], *, key: str) -> None:
    """Page footer listing each LLM request and its EcoLogits impact estimate."""
    st.markdown("---")
    st.markdown(
        '<p style="font-family:\'DM Mono\',monospace;font-size:0.68rem;'
        'letter-spacing:0.15em;color:#8a6a50;text-transform:uppercase;'
        'margin-bottom:0.5rem">🌱 environmental impact of LLM requests · EcoLogits</p>',
        unsafe_allow_html=True,
    )
    if not calls:
        st.caption("No LLM request made from this page yet.")
        return

    estimated = [c for c in calls if c.estimated]
    # No estimate at all → "—", not a misleading 0. Some requests unestimated → the
    # total only covers part of them, so it is a lower bound.
    totals = {
        attr: sum(getattr(c, attr) for c in estimated) if estimated else None
        for attr in ("energy_kwh", "gwp_kgco2eq", "wcf_l", "pe_mj")
    }
    partial = estimated and len(estimated) < len(calls)

    def total(attr: str, scale: float, unit: str) -> str:
        text = _fmt(totals[attr], scale, unit)
        return f"≥ {text}" if partial else text

    requests = f"{len(calls)} request(s)"
    if len(estimated) < len(calls):
        requests += f" · {len(estimated)} estimated"
    cols = st.columns(4)
    cols[0].markdown(metric_card("energy", total("energy_kwh", 1e3, "Wh"),
                                 requests), unsafe_allow_html=True)
    cols[1].markdown(metric_card("GHG emissions", total("gwp_kgco2eq", 1e3, "gCO₂eq"),
                                 "global warming potential"), unsafe_allow_html=True)
    cols[2].markdown(metric_card("water", total("wcf_l", 1e3, "mL"),
                                 "usage-phase consumption"), unsafe_allow_html=True)
    cols[3].markdown(metric_card("primary energy", total("pe_mj", 1e3, "kJ"),
                                 "PE"), unsafe_allow_html=True)

    st.dataframe(
        [
            {
                "time": c.timestamp[11:19],
                "model": c.model,
                "tokens in": c.input_tokens,
                "cached in": c.cached_tokens,
                "tokens out": c.output_tokens,
                "latency": f"{c.latency_s:.1f} s",
                "energy": _fmt(c.energy_kwh, 1e3, "Wh"),
                "GHG": _fmt(c.gwp_kgco2eq, 1e3, "gCO₂eq"),
                "water": _fmt(c.wcf_l, 1e3, "mL"),
                "primary energy": _fmt(c.pe_mj, 1e3, "kJ"),
                "ADPe": _fmt(c.adpe_kgsbeq, 1e3, "gSbeq"),
            }
            for c in reversed(calls)
        ],
        hide_index=True,
        width="stretch",
        key=f"llm_impacts_table_{key}",
    )
    caption = (
        "Estimates from [EcoLogits](https://ecologits.ai) (usage + embodied hardware), "
        "Scaleway Paris datacenter with the French electricity mix."
    )
    if len(estimated) < len(calls):
        caption += " — : no estimate (local Ollama model or unknown model size)."
    input_tokens = sum(c.input_tokens for c in calls)
    if input_tokens:
        cached = sum(c.cached_tokens for c in calls)
        caption += (f" Prompt cache: {cached:,} of {input_tokens:,} input tokens "
                    f"({cached / input_tokens:.0%}) served from the provider's cache.")
    st.caption(caption)
