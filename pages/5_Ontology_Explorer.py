"""Ontology Explorer page — ask questions over an ontology, browse it, run read-only SPARQL, load seed ontologies."""
from __future__ import annotations

import asyncio
import logging
import os
import re
import tempfile

import pandas as pd
import streamlit as st

from cogmaps.config import ONTOLOGY_TOOLCALL_MODELS, model_provider, oxigraph_url
from cogmaps.core.llm_impacts import record_llm_impacts
from cogmaps.ontology.explorer_view import build_explorer_html
from cogmaps.ontology.graph import build_pyvis_html, extract_subgraph
from cogmaps.ontology.olaf_config import collection_ontology_ids, ontology_name_of
from cogmaps.ontology.oxigraph_client import (
    SparqlError,
    export_graph_ttl,
    is_reachable,
    list_graphs,
    run_query,
)
from cogmaps.ontology.search_agent import SearchConversation, SearchTurn, ask_collection
from cogmaps.ontology.seeds import (
    SEED_FORMATS,
    index_seed,
    list_seeds,
    load_seed_from_file,
    load_seed_from_url,
)
from cogmaps.qdrant.store import QdrantStore
from cogmaps.ui.auth import check_password, is_admin, list_visible_collections
from cogmaps.ui.components import (
    empty_state,
    render_llm_impacts_footer,
    render_sidebar,
    section_header,
    session_llm_calls,
)
from cogmaps.ui.styles import apply_global_styles

logger = logging.getLogger(__name__)


@st.cache_data(ttl=15, show_spinner=False)
def _cached_graphs(url: str) -> list[str]:
    return list_graphs(url)


@st.cache_data(ttl=15, show_spinner=False)
def _cached_export_ttl(url: str, uri: str) -> str:
    return export_graph_ttl(url, uri)


@st.cache_data(max_entries=8, show_spinner=False)
def _cached_explorer_html(ttl: str, title: str) -> str:
    return build_explorer_html(ttl, title=title)


@st.cache_data(ttl=30, show_spinner=False)
def _cached_seeds(host: str, port: int):
    return list_seeds(QdrantStore(host, port).client)


apply_global_styles()
if not check_password():
    st.stop()
sb = render_sidebar()

section_header("/explore ontology/", "browse your knowledge model")

_OXIGRAPH_URL = oxigraph_url()

if not sb.is_connected:
    empty_state("⚡", "Qdrant is offline. Start it with <code>docker-compose up -d</code> and refresh.")
    st.stop()

if not is_reachable(_OXIGRAPH_URL):
    empty_state(
        "⚡",
        f"Oxigraph is offline at <code>{_OXIGRAPH_URL}</code>. "
        "Start it with <code>docker-compose up -d</code> and refresh.",
    )
    st.stop()

try:
    graphs = set(_cached_graphs(_OXIGRAPH_URL))
except SparqlError as e:
    st.error(f"Could not list ontologies: {e}")
    st.stop()

store = QdrantStore(sb.qdrant_host, sb.qdrant_port)

# OLAF's own rule for seed ids (olaf.ontology.seed_graph).
_SEED_ID_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_RDF_EXTENSIONS = ["ttl", "turtle", "owl", "rdf", "xml", "nt", "n3", "jsonld", "json"]


def _render_seeds() -> None:
    """The global seed ontologies; admins load new ones from a file or a URL, and reindex them."""
    st.caption(
        "Seeds are reference ontologies (FIBO, schema.org, a domain standard…) shared by every ontology. "
        "A build reuses the terms of the seeds selected for it on /build ontology/: same "
        "meaning → the seed term's own URI, narrower → a local subclass of it."
    )
    if message := st.session_state.pop("seed_message", None):
        st.success(message)

    try:
        seeds = _cached_seeds(sb.qdrant_host, sb.qdrant_port)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not list the seed ontologies: {e}")
        seeds = []
    if seeds:
        st.dataframe(
            pd.DataFrame([
                {"seed": s.seed_id, "graph": f"urn:olaf:seed:{s.seed_id}", "triples": s.triples,
                 "indexed entities": s.indexed_entities if s.indexed_entities is not None else "not indexed"}
                for s in seeds
            ]),
            hide_index=True, use_container_width=True,
        )
    else:
        st.info("No seed ontology loaded yet.")

    if not is_admin():
        st.caption("Seeds are shared by all users: only admins can load them.")
        return

    qdrant_url = f"http://{sb.qdrant_host}:{sb.qdrant_port}"
    seed_ids = [s.seed_id for s in seeds]
    with st.container(border=True):
        st.markdown("**load a seed ontology**")
        source = st.radio("source", ["file", "URL"], horizontal=True, key="seed_source")
        if source == "file":
            upload = st.file_uploader(
                "RDF file (Turtle, RDF/XML, N-Triples, N3, JSON-LD)", type=_RDF_EXTENSIONS, key="seed_file",
            )
        else:
            url = st.text_input("URL", placeholder="https://spec.edmcouncil.org/fibo/ontology/BE/…", key="seed_url")
        col_id, col_fmt = st.columns(2)
        with col_id:
            seed_id = st.text_input(
                "seed id (optional)", key="seed_id",
                help="Letters, digits, '_', '-', '.'. Default: derived from the file name or URL, and then it "
                     "must be new. The id of a loaded seed replaces it.",
            ).strip()
        with col_fmt:
            fmt = st.selectbox(
                "format", ["auto", *SEED_FORMATS], key="seed_format",
                help="Default: guessed from the file extension, the URL's Content-Type or the content.",
            )
        if seed_id in seed_ids:
            st.warning(f"Seed '{seed_id}' is already loaded: loading replaces it.")

        if st.button("⬆ load seed", type="primary"):
            if seed_id and not _SEED_ID_RE.fullmatch(seed_id):
                st.error("Invalid seed id: letters, digits, '_', '-', '.' only (64 at most).")
            elif source == "file" and upload is None:
                st.warning("Choose a file first.")
            elif source == "URL" and not url.strip().startswith(("http://", "https://")):
                st.warning("Enter an http(s) URL.")
            else:
                kwargs = {"qdrant_url": qdrant_url, "seed_id": seed_id or None, "fmt": None if fmt == "auto" else fmt}
                with st.spinner("Loading the seed into Oxigraph and indexing it — a large ontology takes minutes…"):
                    try:
                        if source == "file":
                            report = load_seed_from_file(upload.getvalue(), upload.name, **kwargs)
                        else:
                            report = load_seed_from_url(url.strip(), **kwargs)
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Could not load the seed: {e}")
                        logger.exception("Seed load failed")
                    else:
                        _cached_seeds.clear()
                        _cached_graphs.clear()
                        st.session_state["seed_message"] = report or "Seed loaded."
                        st.rerun()

    if seed_ids:
        with st.expander("reindex a seed"):
            st.caption(
                "Rebuilds a seed's semantic index from Oxigraph — for a seed loaded before seeds were "
                "indexed (\"not indexed\" above), or whose index was lost."
            )
            to_index = st.selectbox("seed", seed_ids, key="seed_to_index")
            if st.button("↻ reindex", key="seed_reindex"):
                with st.spinner(f"Indexing seed '{to_index}'…"):
                    try:
                        report = index_seed(to_index, qdrant_url=qdrant_url)
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Could not index the seed: {e}")
                    else:
                        _cached_seeds.clear()
                        st.session_state["seed_message"] = report or "Seed indexed."
                        st.rerun()


# Ontologies are listed through the collections this user can see, not every
# named graph in Oxigraph — and only those that have been built (the search
# agent's OLAF would otherwise bootstrap an empty ontology on startup).
# One entry per ontology, labelled with its collection (and its name, but for
# a collection's default ontology): {label: (qdrant collection, ontology id)}.
_ontologies = {
    f"{label} — {name}" if (name := ontology_name_of(qname, oid)) else label: (qname, oid)
    for label, qname in list_visible_collections(store.list_collections())
    for oid in collection_ontology_ids(qname, graphs)
}
if not _ontologies:
    empty_state("🧬", "No ontology found yet. Go to <strong>/build ontology/</strong> to build one first.")
    st.markdown("#### 🌱 seed ontologies")
    _render_seeds()
    st.stop()

ontology_label = st.selectbox("ontology", list(_ontologies))
qdrant_col, ontology_id = _ontologies[ontology_label]
graph_uri = f"urn:olaf:{ontology_id}"


def _render_pyvis(ttl: str, *, highlight: set[str] = frozenset()) -> str:
    """Render ``ttl`` with :func:`build_pyvis_html` and return the HTML."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = os.path.join(tmp_dir, "graph.html")
        build_pyvis_html(ttl, path, show_physics_controls=False, highlight=highlight)
        with open(path, encoding="utf-8") as f:
            return f.read()


def _turn_view(turn: SearchTurn) -> dict:
    """Everything the page shows under an answer, computed once when it arrives."""
    view: dict = {"focus": set(), "html": None, "html_focus_only": None, "chunks": []}
    try:
        ttl = export_graph_ttl(_OXIGRAPH_URL, graph_uri)
        uris = turn.trace.touched_uris
        sub_ttl, view["focus"] = extract_subgraph(ttl, uris)
        if view["focus"]:
            focus_ttl, _ = extract_subgraph(ttl, uris, neighbors=False)
            view["html"] = _render_pyvis(sub_ttl, highlight=view["focus"])
            view["html_focus_only"] = _render_pyvis(focus_ttl, highlight=view["focus"])
    except Exception as e:  # noqa: BLE001
        view["graph_error"] = str(e)
        logger.exception("Could not build the answer's subgraph")

    # Chunks cited in the answer first, then the other chunks the agent read.
    read = turn.trace.chunks_read
    cited = turn.cited_chunk_ids
    missing = [cid for cid in cited if cid not in read]
    fetched: dict[str, dict] = {}
    if missing:
        try:
            for p in store.client.retrieve(qdrant_col, ids=missing, with_payload=True, with_vectors=False):
                payload = p.payload or {}
                fetched[str(p.id)] = {
                    "id": str(p.id), "doc_id": payload.get("filename", ""),
                    "chunk_index": payload.get("chunk_number", 0), "text": payload.get("text", ""),
                }
        except Exception:  # noqa: BLE001 — a cited id the model mistyped, or Qdrant hiccup
            logger.warning("Could not fetch cited chunks %s", missing, exc_info=True)
    view["chunks"] = [
        {**(read.get(cid) or fetched[cid]), "cited": True}
        for cid in cited if cid in read or cid in fetched
    ] + [{**c, "cited": False} for cid, c in read.items() if cid not in cited]
    return view


def _render_evidence(turn: SearchTurn, view: dict, key: str) -> None:
    tab_sub, tab_chunks, tab_trace = st.tabs(["🕸 ontology", "📋 chunks", "🔎 trace"])

    with tab_sub:
        if view.get("graph_error"):
            st.error(f"Could not build the subgraph: {view['graph_error']}")
        elif not view["focus"]:
            st.info("The agent did not use any entity of this ontology for this answer.")
        else:
            show_neighbors = st.checkbox("show direct neighbors", value=True, key=f"{key}_neighbors")
            st.markdown(
                f'<p style="font-family:\'DM Mono\',monospace;font-size:0.72rem;color:#8a6a50">'
                f'{len(view["focus"])} entities used by the agent (thick border)'
                f'{" + their direct neighbors" if show_neighbors else ""}</p>',
                unsafe_allow_html=True,
            )
            st.components.v1.html(
                view["html"] if show_neighbors else view["html_focus_only"], height=650, scrolling=True,
            )

    with tab_chunks:
        if not view["chunks"]:
            st.info("The agent did not read any source chunk for this answer.")
        for i, ch in enumerate(view["chunks"]):
            label = f"{i + 1}. {ch.get('doc_id', '')} · chunk {ch.get('chunk_index', '')}"
            with st.expander(label + (" · cited" if ch["cited"] else "")):
                st.caption(f"chunk id: {ch['id']}")
                st.write(ch.get("text", ""))

    with tab_trace:
        if turn.trace.sparql_queries:
            st.markdown("**SPARQL queries**")
            for q in turn.trace.sparql_queries:
                st.code(q["query"], language="sparql")
                if not q["ok"]:
                    st.caption(f"✗ {q['result']}")
        st.markdown(f"**Tool calls** ({len(turn.trace.tool_calls)})")
        st.code(
            "\n".join(
                f"{'✓' if c.ok else '✗'} {c.name}({', '.join(f'{k}={v!r}' for k, v in c.args.items())})"
                for c in turn.trace.tool_calls
            ) or "(none)",
            language="text",
        )


tab_ask, tab_browse, tab_sparql, tab_seeds = st.tabs(["❓ ask", "🕸 browse", "🔎 SPARQL query", "🌱 seeds"])

with tab_ask:
    # One conversation per ontology, so switching collection doesn't mix histories.
    conversations = st.session_state.setdefault("ontology_search", {})
    state = conversations.get(ontology_id)
    if state is None:
        state = conversations[ontology_id] = {"conversation": SearchConversation(ontology_id), "views": []}
    conversation: SearchConversation = state["conversation"]

    col_m, col_r = st.columns([3, 1])
    with col_m:
        model = st.selectbox("model (tool-calling)", ONTOLOGY_TOOLCALL_MODELS)
    with col_r:
        st.markdown('<div style="height:1.75rem"></div>', unsafe_allow_html=True)
        if st.button("↺ new conversation", disabled=not conversation.turns, use_container_width=True):
            conversation.reset()
            state["views"] = []
            st.rerun()

    if not conversation.turns:
        st.caption(
            "Ask a question: the agent searches the ontology (concepts, relations, SPARQL) and reads "
            "the source chunks behind it. Follow-up questions keep the conversation's context."
        )

    for i, (turn, view) in enumerate(zip(conversation.turns, state["views"], strict=False)):
        with st.chat_message("user"):
            st.write(turn.question)
        with st.chat_message("assistant"):
            st.markdown(turn.answer or "_(empty answer)_")
            with st.expander("evidence", expanded=i == len(conversation.turns) - 1):
                _render_evidence(turn, view, key=f"{ontology_id}_{i}")

    question = st.chat_input("ask a question about this ontology…", key=f"ask_{ontology_id}")
    if question:
        _search_api_key = sb.mistral_api_key if model_provider(model) == "mistral" else sb.scaleway_api_key
        if not _search_api_key:
            _key_env = "MISTRAL_API_KEY" if model_provider(model) == "mistral" else "SCALEWAY_API_KEY"
            st.warning(f"Set {_key_env} to use the search agent with `{model}`.")
        else:
            with st.chat_message("user"):
                st.write(question)
            with st.status("searching the ontology…", expanded=True) as status:
                try:
                    with record_llm_impacts(session_llm_calls("ontology_explorer").append):
                        turn = asyncio.run(ask_collection(
                            conversation, question,
                            qdrant_url=f"http://{sb.qdrant_host}:{sb.qdrant_port}",
                            collection=qdrant_col, model=model, api_key=_search_api_key,
                            log=status.write,
                        ))
                    status.write("Building the answer's subgraph…")
                    state["views"].append(_turn_view(turn))
                except Exception as e:  # noqa: BLE001
                    status.update(label="search failed", state="error")
                    st.error(f"Search failed: {e}")
                    logger.exception("Ontology search failed")
                else:
                    status.update(label="done", state="complete")
                    st.rerun()

with tab_browse:
    try:
        ttl = _cached_export_ttl(_OXIGRAPH_URL, graph_uri)
    except SparqlError as e:
        st.error(f"Could not export this ontology: {e}")
    else:
        if not ttl.strip():
            empty_state("🧬", "This ontology graph is empty.")
        else:
            try:
                explorer_html = _cached_explorer_html(ttl, title=ontology_label)
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not render the graph view: {e}")
            else:
                st.components.v1.html(explorer_html, height=850)
                # The same standalone page (search, 1-/2-hop focus…) to open in a browser;
                # vis-network and the fonts load from their CDNs, so it needs internet access.
                st.download_button(
                    "⬇ download interactive view (.html)", explorer_html.encode("utf-8"),
                    file_name=f"{ontology_id}_explorer.html", mime="text/html",
                )

            with st.expander("raw Turtle"):
                st.code(ttl, language="turtle")
                st.download_button(
                    "download .ttl", ttl.encode("utf-8"),
                    file_name=f"{ontology_id}.ttl", mime="text/turtle",
                )

with tab_sparql:
    st.caption("Read-only SPARQL against Oxigraph — SELECT, ASK, CONSTRUCT, or DESCRIBE.")
    default_query = f"SELECT ?s ?p ?o WHERE {{\n  GRAPH <{graph_uri}> {{ ?s ?p ?o }}\n}}\nLIMIT 50"
    query = st.text_area("SPARQL query", value=default_query, height=180)

    if st.button("▶ run query", type="primary"):
        try:
            kind, payload = run_query(_OXIGRAPH_URL, query)
        except SparqlError as e:
            st.error(str(e))
        else:
            if kind == "table":
                if payload.get("boolean") is not None:
                    st.write(f"**{payload['boolean']}**")
                else:
                    bindings = payload.get("results", {}).get("bindings", [])
                    variables = payload.get("head", {}).get("vars", [])
                    if not bindings:
                        st.info("No results.")
                    else:
                        rows = [
                            {v: b.get(v, {}).get("value", "") for v in variables}
                            for b in bindings
                        ]
                        st.dataframe(pd.DataFrame(rows), use_container_width=True)
            else:
                st.code(payload, language="turtle")

with tab_seeds:
    _render_seeds()

render_llm_impacts_footer(session_llm_calls("ontology_explorer"), key="ontology_explorer")
