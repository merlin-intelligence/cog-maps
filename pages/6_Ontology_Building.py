"""Ontology Building page — OLAF (MCP) + Oxigraph, driven by a tool-calling LLM agent."""
from __future__ import annotations

import asyncio
import os
import tempfile
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from cogmaps.config import (
    ONTOLOGY_TOOLCALL_MODELS,
    domain_discovery_model,
    model_provider,
    oxigraph_url,
)
from cogmaps.core.llm_impacts import LLMCallImpact, record_llm_impacts
from cogmaps.ontology.cleanup import list_all_graphs
from cogmaps.ontology.domain_discovery import (
    discover_domain,
    load_blueprint,
    load_manual_guidelines,
    save_blueprint,
    save_manual_guidelines,
)
from cogmaps.ontology.editing_agent import (
    ChunkSources,
    EditConversation,
    EditTurn,
    apply_changes,
    olaf_for,
    restore_and_reindex,
)
from cogmaps.ontology.editing_agent import ask as edit_ask
from cogmaps.ontology.graph import build_pyvis_html
from cogmaps.ontology.olaf_config import (
    alignment_path_for,
    collection_ontology_ids,
    export_oxigraph_ontology_ttl,
    has_ontology_content,
    list_backups,
    ontology_id_for,
    ontology_name_of,
    restore_oxigraph_graph,
    sanitize_ontology_id,
    save_backup,
    ttl_path_for,
)
from cogmaps.ontology.prompts import format_domain_guidelines
from cogmaps.ontology.runner import (
    OntologyJobRunner,
    build_domain_mode,
    build_seed_ids,
    chunk_collections_for,
    final_export,
)
from cogmaps.ontology.seeds import SEED_GRAPH_PREFIX
from cogmaps.qdrant.store import QdrantStore
from cogmaps.ui.auth import check_password, is_admin, list_visible_collections
from cogmaps.ui.components import (
    empty_state,
    get_embedder,
    ontology_job_store,
    render_llm_impacts_footer,
    render_sidebar,
    section_header,
    session_llm_calls,
)
from cogmaps.ui.styles import apply_global_styles

# ── Module-level singletons (one per server process, shared across sessions) ──

@st.cache_resource
def _ontology_job_runner(qdrant_host: str, qdrant_port: int) -> OntologyJobRunner:
    return OntologyJobRunner(ontology_job_store(), qdrant_host, qdrant_port)


@st.cache_data(ttl=15, show_spinner=False)
def _oxigraph_ttl(ontology_id: str, url: str) -> str | None:
    """Current Turtle of the ontology's named graph in Oxigraph, if it has content.

    Cached briefly so ordinary page interactions don't each hit Oxigraph; a
    short timeout keeps the page responsive when Oxigraph is down.
    """
    ttl = export_oxigraph_ontology_ttl(ontology_id, url, timeout=3)
    return ttl if has_ontology_content(ttl) else None


@st.cache_data(ttl=15, show_spinner=False)
def _oxigraph_graphs() -> list[str]:
    """All named graphs in Oxigraph, fetched once and shared across collection lookups."""
    return list_all_graphs()


@st.cache_data(ttl=60, show_spinner=False)
def _collection_filenames(qdrant_host: str, qdrant_port: int, collection: str) -> list[str]:
    """Distinct filenames in a Qdrant collection, cached so reruns don't re-scroll every chunk."""
    return sorted(QdrantStore(qdrant_host, qdrant_port).existing_filenames(collection))


@st.cache_data(max_entries=8, show_spinner=False)
def _pyvis_graph_html(ttl: str, show_inferred: bool) -> str:
    """Render ``ttl`` with :func:`build_pyvis_html`, cached while the Turtle is unchanged."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = os.path.join(tmp_dir, "graph.html")
        build_pyvis_html(ttl, path, show_inferred=show_inferred)
        with open(path, encoding="utf-8") as f:
            return f.read()


def _show_results() -> None:
    """Refetch the ontology and rerun the whole page.

    Called from inside the job-status fragment, where a plain rerun would only
    redraw the fragment — not the results section below it.
    """
    _oxigraph_ttl.clear()
    _oxigraph_graphs.clear()
    st.rerun(scope="app")


# ── Page setup ────────────────────────────────────────────────────────

apply_global_styles()
if not check_password():
    st.stop()
sb = render_sidebar()


def _api_key_for(model: str) -> str:
    return sb.mistral_api_key if model_provider(model) == "mistral" else sb.scaleway_api_key


def _missing_key_env(model: str) -> str:
    return "MISTRAL_API_KEY" if model_provider(model) == "mistral" else "SCALEWAY_API_KEY"

section_header("/build ontology/", "construct your knowledge model")

if not sb.is_connected:
    empty_state("⚡", "Qdrant is offline. Start it with <code>docker-compose up -d</code> and refresh.")
    st.stop()

store = QdrantStore(sb.qdrant_host, sb.qdrant_port)
_visible = list_visible_collections(store.list_collections())
# Building an ontology writes into the shared Oxigraph store, same write
# permission model as ingestion: non-admins can only act on their own
# private collections.
_editable = _visible if is_admin() else [
    (label, qname) for label, qname in _visible if not label.startswith("[public] ")
]

if not _editable:
    empty_state("📂", "No collections found. Go to <strong>/enrich corpus/</strong> to ingest documents first.")
    st.stop()

col_labels = [label for label, _ in _editable]
col_map = dict(_editable)

collection_name = st.selectbox("collection", col_labels)
qdrant_col = col_map[collection_name]
# A collection can have several ontologies: its default one, and others named here.
_default_ontology_id = sanitize_ontology_id(qdrant_col)
_NEW_ONTOLOGY = "+ new ontology"
_ontology_key = f"ontology_{qdrant_col}"
_graphs = _oxigraph_graphs()
_ontology_ids = list(dict.fromkeys([
    _default_ontology_id,
    *collection_ontology_ids(qdrant_col, _graphs),
    # also those of builds not exported yet (running, or failed before their first concept)
    *ontology_job_store().ontology_ids_for(qdrant_col),
]))
# Set by a build launch (once the selectbox is drawn, its value can't change in that run).
if _launched := st.session_state.pop(f"{_ontology_key}_next", None):
    st.session_state[_ontology_key] = _launched
# A radio, not a selectbox: a selectbox's search box reads as a place to type a name.
_ontology_choice = st.radio(
    "ontology",
    [*_ontology_ids, _NEW_ONTOLOGY],
    format_func=lambda oid: oid if oid == _NEW_ONTOLOGY else (ontology_name_of(qdrant_col, oid) or "default"),
    horizontal=True,
    key=_ontology_key,
    help="Each ontology of the collection is built separately — its own graph, and its own progress "
         "through the chunks. Create a new one to build another version from the same documents.",
)
_NEW_MODES = {
    "build": "from documents", "merge": "by merging two ontologies", "edit": "by editing an existing one (chat)",
}
_new_mode = "build"
if _ontology_choice == _NEW_ONTOLOGY:
    _new_mode = st.radio(
        "create it", list(_NEW_MODES), format_func=_NEW_MODES.get, horizontal=True,
        key=f"new_ontology_mode_{qdrant_col}",
        help="Build it from this collection's documents, merge two existing ontologies into it — "
             "e.g. two built from different collections —, or copy an existing one and modify it by "
             "chatting with an agent (the original is left unchanged).",
    )
    _new_name = st.text_input(
        "new ontology name",
        placeholder={"build": "e.g. v2, legal…", "merge": "e.g. merged…", "edit": "e.g. reviewed…"}[_new_mode],
        key=f"new_ontology_name_{qdrant_col}",
        help="Letters and digits; other characters become '_'.",
    )
    ontology_id = ontology_id_for(qdrant_col, _new_name)
    if ontology_id == _default_ontology_id:
        st.info("Name the new ontology to create it.")
        st.stop()
    if ontology_id in _ontology_ids:
        if _new_mode in ("merge", "edit"):
            st.warning(f"The collection already has an ontology named “{ontology_name_of(qdrant_col, ontology_id)}”: "
                       f"{'merge' if _new_mode == 'merge' else 'copy'} into a new one.")
            st.stop()
        st.warning(f"The collection already has an ontology named “{ontology_name_of(qdrant_col, ontology_id)}”: "
                   "a build will extend it.")
else:
    ontology_id = _ontology_choice
st.caption(f"ontology id: `{ontology_id}`" + (" — repeated builds on this ontology extend it" if _new_mode == "build" else ""))

# The ontologies that can be merged: those of every collection the user can see → their collection.
_collection_labels = {qname: label for label, qname in _visible}
_source_ontologies = {oid: qname for _, qname in _visible for oid in collection_ontology_ids(qname, _graphs)}

filenames = _collection_filenames(sb.qdrant_host, sb.qdrant_port, qdrant_col)

# ── Job helpers ───────────────────────────────────────────────────────

# Builds, merges, copies to edit and reasoning runs each have their own active job, shown in their
# own section of the page: "build", "merge" or "edit" above the results, "reasoning" in the Reasoning section.
_JOB_KINDS = {"build": "ontology build", "merge": "merge", "edit": "copy", "reasoning": "reasoning"}


def _active_job_key(job_type: str) -> str:
    return f"ontology_active_{job_type}_job_id"


def _activate_job(job_id: str, job_type: str) -> None:
    st.session_state[_active_job_key(job_type)] = job_id


def _job_log(job_id: str) -> str:
    """The job's log so far. Kept per job in the session, so each refresh only fetches
    the new lines."""
    key = f"ontology_log_{job_id}"
    cursor, buf = st.session_state.get(key, (0, ""))
    new_entries = ontology_job_store().get_logs(job_id, after_rowid=cursor)
    if new_entries:
        rowids, messages = zip(*new_entries, strict=True)
        cursor, buf = rowids[-1], buf + "\n".join(messages) + "\n"
        st.session_state[key] = (cursor, buf)
    return buf


_PROBLEM_COLUMNS = {
    "unsatisfiable": "unsatisfiable classes",
    "cycles": "classes in subclass cycles",
    "domain": "domain violations",
    "range": "range violations",
    "untyped": "untyped individuals",
    "kind": "property kind mismatches",
    "unknown_terms": "unknown vocabulary terms",
    "orphans": "orphans",
}


def _render_reasoning_result(result: dict) -> None:
    """What a reasoning run did: merges, disjointness, inferences, and the problem counts of
    every check (before the fixes, after each round)."""
    if isinstance(result, list):  # runs recorded before dedup/enrich/infer: the checks only
        result = {"checks": result}
    history = result.get("checks") or []
    inferences = result.get("inferences")
    cols = st.columns(4)
    cols[0].metric("changes applied", result.get("changes", 0))
    cols[1].metric("duplicate candidates", result.get("dedup_pairs", 0))
    cols[2].metric("disjoint pairs declared", result.get("disjoint_added", 0))
    cols[3].metric(
        "inferences materialized",
        "—" if not inferences or "materialized" not in inferences else inferences["materialized"],
        help="Triples the reasoner entails but the ontology doesn't assert, written into it marked as "
             "inferred (no source chunk). Shown as dotted edges in the graph view.",
    )
    if not history:
        return
    rows = [
        {
            "check": h["label"],
            "consistent": "?" if h["consistent"] is None else ("yes" if h["consistent"] else "no"),
            **{label: h.get(key, 0) for key, label in _PROBLEM_COLUMNS.items()},
        }
        for h in history
    ]
    st.dataframe(rows, hide_index=True, use_container_width=True)
    if any(h.get("reasoner_error") for h in history):
        st.warning(
            "The OWL reasoner (Pellet) could not run — only the SPARQL integrity checks did. "
            "It needs a Java 11+ runtime on the server; see the reasoning log for the error."
        )


def _job_to_show(job_type: str) -> str | None:
    """The job a section's log window shows: the one launched from this session, if it is
    about the selected collection, otherwise the collection's latest job of that type — so
    a running job is picked up again, and a finished one's log is still there, after a
    reload or a tab closure."""
    job_id = st.session_state.get(_active_job_key(job_type))
    if job_id:
        job = ontology_job_store().get_job(job_id)
        if job and job["collection"] == qdrant_col and job["ontology_id"] == ontology_id:
            return job_id
    latest = ontology_job_store().latest_job_for(qdrant_col, job_type, ontology_id)
    return latest["id"] if latest else None


def _render_build_result(result: dict) -> None:
    """How many chunks the build left pending — whether it needs re-launching."""
    pending = result.get("pending_chunks")
    if pending is None:
        return  # builds from before the count was kept, or the count failed
    if pending:
        st.warning(f"{pending} chunk(s) still pending — re-launch the build to process them "
                   "(processed chunks are skipped).")
    else:
        st.caption("0 chunks pending — every chunk has been processed.")


@st.fragment(run_every=2.0)
def _render_job_status(job_type: str) -> None:
    job_id = _job_to_show(job_type)
    if not job_id:
        return
    job = ontology_job_store().get_job(job_id)
    if not job:
        return

    status = job["status"]
    icons = {"pending": "⏳", "running": "⚙️", "done": "✅", "failed": "❌"}
    st.markdown(
        f"**{icons.get(status, '·')} {_JOB_KINDS[job_type]}** — `{status}` "
        f"<span style='opacity:0.6'>· started {job['created_at'][:16].replace('T', ' ')} · {job['llm_model']}</span>",
        unsafe_allow_html=True,
    )

    cur, tot = job["progress_current"], job["progress_total"]
    if status in ("pending", "running"):
        st.progress(min(cur / tot, 1.0) if tot > 0 else 0)
        if tot > 0:
            st.caption(f"{'iteration' if job_type == 'build' else 'step'} {cur} / {tot}")

    log = _job_log(job_id)
    if log:
        with st.expander(f"{job_type} log", expanded=(status == "running")):
            # Fixed height: the log scrolls instead of pushing the page down.
            with st.container(height=420):
                st.code(log.strip(), language=None)
            st.download_button(
                "download log", log.encode("utf-8"),
                file_name=f"{job_type}-{job['created_at'][:19].replace(':', '')}.log", mime="text/plain",
                key=f"download_log_{job_id}",
            )

    if status == "done":
        st.success(f"{_JOB_KINDS[job_type].capitalize()} complete!")
        if job_type == "build":
            _render_build_result(job["result"] or {})
        elif job_type == "reasoning":
            _render_reasoning_result(job["result"] or {})
        elif job_type == "merge":
            _render_merge_result(job["result"] or {})
    elif status == "failed":
        st.error(f"{_JOB_KINDS[job_type].capitalize()} failed — see the log above."
                 + (" Delete this ontology from /manage/ to merge again." if job_type == "merge" else "")
                 + (" Delete this ontology from /manage/ to copy again." if job_type == "edit" else ""))

    # Once per job, refresh the results section when it ends: the ontology changed. Only
    # for a job watched while it ran — not for an old run shown again after a reload.
    shown_key = "ontology_results_shown_for"
    if status in ("pending", "running"):
        st.session_state.setdefault("ontology_watched_jobs", set()).add(job_id)
    elif job_id in st.session_state.get("ontology_watched_jobs", set()) and \
            st.session_state.get(shown_key) != job_id:
        st.session_state[shown_key] = job_id
        _show_results()


# ── Domain discovery ────────────────────────────────────────────────────

_discovery_model = domain_discovery_model()


def _blueprint_version_key(collection: str) -> str:
    return f"ontology_blueprint_version_{collection}"


def _blueprint_changed(message: str | None = None) -> None:
    """Call after the saved blueprint changes, right before st.rerun().

    Bumps the version embedded in the editor widget's key so it is rebuilt
    from the saved blueprint — otherwise Streamlit keeps the text previously
    typed instead of showing, say, a fresh discovery.
    Also queues ``message`` to display after the rerun.
    """
    key = _blueprint_version_key(qdrant_col)
    st.session_state[key] = st.session_state.get(key, 0) + 1
    if message:
        st.session_state["ontology_blueprint_flash"] = message


def _run_discovery() -> None:
    if not _api_key_for(_discovery_model):
        st.warning(f"Set {_missing_key_env(_discovery_model)} to run domain discovery with `{_discovery_model}`.")
        return
    with st.spinner(f"Profiling corpus and synthesizing domain pillars with {_discovery_model}..."):
        try:
            with record_llm_impacts(session_llm_calls("ontology_building").append):
                discover_domain(store, qdrant_col, model=_discovery_model, force=True)
        except Exception as err:  # noqa: BLE001
            st.error(f"Domain discovery failed: {err}")
            return
    _blueprint_changed("Domain discovery complete!")
    st.rerun()


# Starting point of guidelines written by hand: the shape of the generated ones.
_GUIDELINES_TEMPLATE = """When analyzing <your domain> text, systematically identify and extract:
1. **<First dimension> (`owl:Class` subClassOf <ParentClass>):**
   Candidate concepts: <Concept A>, <Concept B>, <Concept C>.
   Expected relations: <relationA>, <relationB>.
2. **<Second dimension> (`owl:Class` subClassOf <ParentClass>):**
   Candidate concepts: ...
3. **Key Institutions & Specific Named Individuals (`owl:NamedIndividual`):**
   Concrete named entities with unique identity, e.g. <entity categories>.
   Use `individual_create` with the URI of the `owl:Class` this entity is an instance of.

### Cross-Pillar Relationships & Interconnections:
- <theme linking two dimensions>
"""


_DOMAIN_MODES = {
    "none": "none — default prompt",
    "llm": "LLM discovery",
    "manual": "written by hand",
}

_flash_msg = st.session_state.pop("ontology_blueprint_flash", None)
# Prefix for every editor widget key; changes whenever the saved blueprint does.
_bp_key = f"{qdrant_col}_v{st.session_state.get(_blueprint_version_key(qdrant_col), 0)}"


def _render_build() -> None:
    """Domain guidance, then the documents and the seeds of a build, and its launch."""
    with st.container(border=True):
        if _flash_msg:
            st.success(_flash_msg)
        st.markdown("#### 🧬 Domain guidance")
        domain_mode = st.radio(
            "domain guidance",
            list(_DOMAIN_MODES),
            index=list(_DOMAIN_MODES).index(build_domain_mode(ontology_job_store(), qdrant_col, ontology_id)),
            format_func=_DOMAIN_MODES.get,
            horizontal=True,
            label_visibility="collapsed",
            key=f"domain_mode_{ontology_id}",
            help="Optional text added to the agent's prompt to tailor it to this corpus. "
                 "Defaults to the choice of this ontology's last build.",
        )

        if domain_mode == "none":
            st.caption("The agent uses the default, domain-neutral prompt.")

        elif domain_mode == "llm":
            blueprint = load_blueprint(qdrant_col)
            col_d1, col_d2 = st.columns([0.72, 0.28], vertical_alignment="center")
            with col_d1:
                if blueprint:
                    st.markdown(
                        f"**Inferred Domain:** {blueprint.inferred_domain} &nbsp;·&nbsp; "
                        f"`{blueprint.epistemological_nature}`"
                    )
                    if blueprint.generated_at:
                        st.caption(
                            f"discovered {blueprint.generated_at[:16].replace('T', ' ')} "
                            f"from {blueprint.source_document_count} document(s)"
                            + (" · ✍️ edited by hand" if blueprint.guidelines else "")
                        )
                    if blueprint.source_document_count is not None and blueprint.source_document_count != len(filenames):
                        st.warning(
                            f"The collection now has {len(filenames)} document(s) — "
                            "this blueprint may be out of date. Consider re-discovering."
                        )
                else:
                    st.caption(
                        f"Not discovered yet: run it now to review and edit the result, or it runs "
                        f"at launch (**{_discovery_model}**)."
                    )
            with col_d2:
                if blueprint:
                    # Replaces the text, hand edits included: confirm first.
                    with st.popover("↻ re-discover", use_container_width=True):
                        st.caption("Replaces the current text — and your edits — with a new LLM discovery.")
                        if st.button("confirm re-discover", key=f"bp_rediscover_{_bp_key}"):
                            _run_discovery()
                elif st.button("🔍 discover", use_container_width=True):
                    _run_discovery()

            if blueprint:
                with st.form(key=f"edit_blueprint_text_{_bp_key}"):
                    guidelines_text = st.text_area(
                        "Discovered guidelines — edit them freely (markdown)",
                        value=format_domain_guidelines(blueprint),
                        height=420,
                        key=f"bp_text_{_bp_key}",
                    )
                    if st.form_submit_button("💾 Save", type="primary"):
                        blueprint.guidelines = guidelines_text.strip() or None
                        save_blueprint(qdrant_col, blueprint)
                        _blueprint_changed("Domain guidelines saved!")
                        st.rerun()

        else:
            with st.form(key=f"edit_manual_guidelines_{_bp_key}"):
                manual_text = st.text_area(
                    "Your guidelines (markdown)",
                    value=load_manual_guidelines(qdrant_col) or _GUIDELINES_TEMPLATE,
                    height=420,
                    key=f"manual_text_{_bp_key}",
                )
                if st.form_submit_button("💾 Save", type="primary"):
                    save_manual_guidelines(qdrant_col, manual_text.strip())
                    _blueprint_changed("Domain guidelines saved!")
                    st.rerun()
            if not load_manual_guidelines(qdrant_col):
                st.caption("Not saved yet — the build only uses saved text.")

    # ── Document selection & launch ──

    if not filenames:
        empty_state("📄", "No documents in this collection yet.")
    else:
        selected_docs = st.multiselect(
            "documents to include in this build",
            filenames,
            default=filenames,
            help="Deselect any document to exclude it from this build. Chunks already "
                 "processed in a previous build are skipped automatically.",
        )
        model = st.selectbox("model (tool-calling)", ONTOLOGY_TOOLCALL_MODELS)
        available_seeds = sorted(
            g[len(SEED_GRAPH_PREFIX):] for g in _graphs if g.startswith(SEED_GRAPH_PREFIX)
        )
        if available_seeds:
            last_seeds = build_seed_ids(ontology_job_store(), qdrant_col, ontology_id)
            selected_seeds = st.multiselect(
                "seed ontologies to reuse",
                available_seeds,
                default=[s for s in last_seeds if s in available_seeds],
                help="Reference ontologies the agent searches and reuses terms from (classes, properties, "
                     "individuals), under their own URIs — new classes become subclasses of seed classes where "
                     "that is true. Defaults to the seeds of this ontology's last build. "
                     "Load seeds from /explore ontology/.",
            )
        else:
            selected_seeds = []
            st.caption("No seed ontology loaded — load reference ontologies from /explore ontology/ to reuse them here.")

        if not _api_key_for(model):
            st.warning(f"Set {_missing_key_env(model)} to run the ontology-building agent with `{model}`.")
        elif (domain_mode == "llm" and not _api_key_for(_discovery_model)
              and load_blueprint(qdrant_col) is None):
            # The build synthesizes a blueprint only when none is saved yet.
            st.warning(
                f"Set {_missing_key_env(_discovery_model)} to run domain discovery with "
                f"`{_discovery_model}`, or pick another domain mode."
            )
        elif st.button("▶ launch build", type="primary"):
            if not selected_docs:
                st.warning("Select at least one document.")
            else:
                job_id = str(uuid.uuid4())
                ontology_job_store().create_job(
                    job_id=job_id,
                    collection=qdrant_col,
                    ontology_id=ontology_id,
                    doc_filenames=selected_docs,
                    llm_provider=model_provider(model),
                    llm_model=model,
                    use_domain_discovery=domain_mode != "none",
                    options={"seed_ids": selected_seeds, "domain_mode": domain_mode},
                )
                _ontology_job_runner(sb.qdrant_host, sb.qdrant_port).submit(job_id)
                _activate_job(job_id, "build")
                # A new ontology is now one of the collection's: select it.
                st.session_state[f"{_ontology_key}_next"] = ontology_id
                st.rerun()

    _render_job_status("build")


# ── Merge ──────────────────────────────────────────────────────────────

def _ontology_label(oid: str) -> str:
    """"collection · name" of one of the ontologies that can be merged (else its id: one since deleted)."""
    if (collection := _source_ontologies.get(oid)) is None:
        return oid
    return f"{_collection_labels.get(collection, collection)} · {ontology_name_of(collection, oid) or 'default'}"


def _render_merge_form() -> None:
    """Pick the two ontologies to merge into the new one, and launch the merge."""
    sources = [oid for oid in _source_ontologies if oid != ontology_id]
    if len(sources) < 2:
        empty_state("🔀", "Merging needs two built ontologies — build them first.")
        return
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        reference = st.selectbox(
            "reference ontology", sources, format_func=_ontology_label, key=f"merge_reference_{ontology_id}",
            help="Kept as it is: when an entity of the other ontology means the same thing as one of its own, "
                 "it is merged into it, under this one's URI, label and definition. Pick the better curated one.",
        )
    with col_m2:
        other = st.selectbox(
            "ontology merged into it", [oid for oid in sources if oid != reference], format_func=_ontology_label,
            key=f"merge_other_{ontology_id}",
        )
    model = st.selectbox("model", ONTOLOGY_TOOLCALL_MODELS, key="merge_model")
    with st.expander("options"):
        min_confidence = st.slider(
            "min confidence", 0.5, 0.95, 0.7, 0.05,
            help="Correspondences the LLM is less sure of are only listed in the alignment, not applied.",
        )
    st.caption(
        "The two ontologies are copied into the new one and left unchanged. Their entities are aligned — "
        "the LLM judges each pair of similar ones: same thing (merged), more specific (linked under it) or "
        "unrelated — from their definitions and source text."
    )
    if not _api_key_for(model):
        st.warning(f"Set {_missing_key_env(model)} to run the merging agent with `{model}`.")
    elif st.button("▶ launch merge", type="primary"):
        job_id = str(uuid.uuid4())
        ontology_job_store().create_job(
            job_id=job_id,
            collection=qdrant_col,
            ontology_id=ontology_id,
            doc_filenames=[],
            llm_provider=model_provider(model),
            llm_model=model,
            job_type="merge",
            options={
                "reference": reference, "other": other,
                "reference_collection": _source_ontologies[reference],
                "other_collection": _source_ontologies[other],
                "min_confidence": min_confidence,
                # What the reasoning on the merged ontology works with.
                "seed_ids": list(dict.fromkeys(
                    seed for oid in (reference, other)
                    for seed in build_seed_ids(ontology_job_store(), _source_ontologies[oid], oid)
                )),
            },
        )
        _ontology_job_runner(sb.qdrant_host, sb.qdrant_port).submit(job_id)
        _activate_job(job_id, "merge")
        st.session_state[f"{_ontology_key}_next"] = ontology_id
        st.rerun()


def _render_merge_result(result: dict) -> None:
    """What a merge did: correspondences applied or not, the alignment, and the final check."""
    cols = st.columns(3)
    cols[0].metric("entities merged", result.get("equivalent", 0),
                   help="Entities of the other ontology judged the same as one of the reference: now one.")
    cols[1].metric("subclass links added", result.get("subsumptions", 0),
                   help="An entity judged more specific than one of the other ontology is linked under it.")
    cols[2].metric("not applied", result.get("not_applied", 0),
                   help="Correspondences below the min confidence, or whose domain/range don't fit: "
                        "only listed in the alignment, to review.")
    if issues := (result.get("check") or {}).get("issues"):
        st.info(f"The check of the merged ontology found {issues} issue(s) — run the reasoning "
                "below to fix them and merge the remaining duplicates.")
    if rows := result.get("correspondences"):
        with st.expander(f"alignment ({len(rows)} correspondences)"):
            st.dataframe(rows, hide_index=True, use_container_width=True)
            alignment_file = alignment_path_for(qdrant_col, ontology_id)
            if os.path.exists(alignment_file):
                with open(alignment_file, encoding="utf-8") as f:
                    st.download_button(
                        "download alignment (SSSOM)", f.read().encode("utf-8"),
                        file_name=f"{ontology_id}.alignment.sssom.tsv", mime="text/tab-separated-values",
                    )


def _render_merge_info(job: dict) -> None:
    """A merged ontology: where it comes from, and its merge run."""
    with st.container(border=True):
        options = job["options"]
        st.markdown("#### 🔀 Merged ontology")
        st.caption(
            f"**{_ontology_label(options['other'])}** merged into **{_ontology_label(options['reference'])}** "
            "(reference). Not extended by builds: refine it with the reasoning below."
        )
        _render_job_status("merge")


# ── Edit (copy + chat) ─────────────────────────────────────────────────

def _render_edit_form() -> None:
    """Pick the ontology to copy into the new one, and launch the copy."""
    sources = [oid for oid in _source_ontologies if oid != ontology_id]
    if not sources:
        empty_state("✏️", "Editing needs a built ontology to start from — build one first.")
        return
    source = st.selectbox(
        "ontology to start from", sources, format_func=_ontology_label, key=f"edit_source_{ontology_id}",
        help="Copied into the new ontology with its source chunks and semantic index; left unchanged itself.",
    )
    st.caption(
        "The ontology is copied, then you modify the copy by chatting with an agent: ask it for a review or "
        "for changes. It proposes each change with its reason, grounded in the source chunks; you pick the "
        "ones to apply. Changes keep the links to the source chunks and the semantic search up to date."
    )
    if st.button("▶ create the copy", type="primary"):
        job_id = str(uuid.uuid4())
        source_collection = _source_ontologies[source]
        ontology_job_store().create_job(
            job_id=job_id,
            collection=qdrant_col,
            ontology_id=ontology_id,
            doc_filenames=[],
            llm_provider="",
            llm_model="",
            job_type="edit",
            options={
                "source": source, "source_collection": source_collection,
                "seed_ids": build_seed_ids(ontology_job_store(), source_collection, source),
            },
        )
        _ontology_job_runner(sb.qdrant_host, sb.qdrant_port).submit(job_id)
        _activate_job(job_id, "edit")
        st.session_state[f"{_ontology_key}_next"] = ontology_id
        st.rerun()


_CHANGE_ICONS = {"proposed": "•", "applied": "✅", "failed": "❌", "discarded": "—", "undone": "↺"}


def _write_ttl_file(turtle: str) -> None:
    """Keep the on-disk fallback copy of the ontology in step with Oxigraph."""
    path = ttl_path_for(qdrant_col, ontology_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(turtle)


def _apply_turn(conversation: EditConversation, turn: EditTurn, selected: list[int], job_id: str, model: str) -> None:
    """Back the ontology up, then apply the selected proposals through OLAF."""
    qdrant_url = f"http://{sb.qdrant_host}:{sb.qdrant_port}"
    with st.status("applying the changes…", expanded=True) as status:
        try:
            before = export_oxigraph_ontology_ttl(ontology_id, oxigraph_url())
            if not has_ontology_content(before):
                raise RuntimeError("could not read the ontology from Oxigraph to back it up")
            turn.backup_path = str(save_backup(qdrant_col, ontology_id, before))

            async def run() -> list:
                async with olaf_for(qdrant_url=qdrant_url, collection=qdrant_col, ontology_id=ontology_id,
                                    seed_ids=build_seed_ids(ontology_job_store(), qdrant_col, ontology_id),
                                    log=status.write) as session:
                    done = await apply_changes(session, conversation, turn, selected, log=status.write)
                    await final_export(session, ontology_id, export_cb=_write_ttl_file, log=status.write)
                    return done

            done = asyncio.run(run())
        except Exception as e:  # noqa: BLE001
            status.update(label="apply failed", state="error")
            st.error(f"Applying the changes failed: {e}")
            return
        for change in done:
            ontology_job_store().append_log(job_id, f"[chat edit, {model}] {change.as_note()}")
        status.update(label="changes applied", state="complete")
    _oxigraph_ttl.clear()
    st.rerun()


def _undo_turn(conversation: EditConversation, turn: EditTurn, job_id: str) -> None:
    """Put the ontology back as it was before the turn's changes: graph and semantic index."""
    with st.spinner("restoring the ontology and rebuilding its semantic index…"):
        try:
            backup = Path(turn.backup_path).read_text(encoding="utf-8")
            restore_and_reindex(qdrant_url=f"http://{sb.qdrant_host}:{sb.qdrant_port}", collection=qdrant_col,
                                ontology_id=ontology_id, ttl=backup)
        except Exception as e:  # noqa: BLE001
            st.error(f"Undo failed: {e}")
            return
    _write_ttl_file(backup)
    for change in turn.changes:
        if change.status == "applied":
            change.status = "undone"
    turn.backup_path = None
    conversation.pending_note = (
        "[The user undid the changes applied after your previous turn: the ontology is back as it was "
        "before them.]"
    )
    ontology_job_store().append_log(job_id, f"[chat edit] changes of “{turn.request[:80]}” undone.")
    _oxigraph_ttl.clear()
    st.rerun()


def _render_turn_changes(conversation: EditConversation, turn: EditTurn, i: int, job_id: str,
                         model: str, busy: bool) -> None:
    last = i == len(conversation.turns) - 1
    if turn.pending and last:
        st.markdown(f"**{len(turn.pending)} proposed change(s)** — pick those to apply:")
        rows = [{"apply": True, "#": c.id, "change": c.describe(), "reason": c.reason} for c in turn.pending]
        edited = st.data_editor(
            pd.DataFrame(rows), hide_index=True, use_container_width=True, key=f"edit_pick_{ontology_id}_{i}",
            disabled=["#", "change", "reason"],
            column_config={"apply": st.column_config.CheckboxColumn(width="small")},
        )
        selected = [int(i) for i in edited.loc[edited["apply"], "#"]]
        col_a, col_d = st.columns(2)
        if col_a.button(f"✅ apply {len(selected)} change(s)", type="primary", disabled=busy or not selected,
                        use_container_width=True, key=f"edit_apply_{ontology_id}_{i}",
                        help="A job is running on this ontology." if busy else None):
            _apply_turn(conversation, turn, selected, job_id, model)
        if col_d.button("✗ discard all", use_container_width=True, key=f"edit_discard_{ontology_id}_{i}"):
            conversation.settle()
            st.rerun()
        return
    rows = [
        {"": _CHANGE_ICONS.get(c.status, "·"), "#": c.id, "change": c.describe(), "status": c.status,
         "result": c.result, "reason": c.reason}
        for c in turn.changes
    ]
    st.dataframe(rows, hide_index=True, use_container_width=True)
    later_applied = any(t.backup_path for t in conversation.turns[i + 1:])
    if turn.backup_path and not later_applied and st.button(
        "↺ undo these changes", disabled=busy, key=f"edit_undo_{ontology_id}_{i}",
        help="Restores the ontology as it was before them, and rebuilds its semantic index.",
    ):
        _undo_turn(conversation, turn, job_id)


def _render_edit_chat(job_id: str) -> None:
    """The conversation with the editing agent: requests, proposals to validate, results."""
    conversations = st.session_state.setdefault("ontology_edit", {})
    conversation: EditConversation = conversations.setdefault(ontology_id, EditConversation(ontology_id))
    latest = ontology_job_store().latest_job_for(qdrant_col, ontology_id=ontology_id)
    busy = latest is not None and latest["status"] in ("running", "pending")

    st.markdown("##### 💬 Edit with the agent")
    col_m, col_r = st.columns([3, 1])
    with col_m:
        model = st.selectbox("model (tool-calling)", ONTOLOGY_TOOLCALL_MODELS, key="edit_model")
    with col_r:
        st.markdown('<div style="height:1.75rem"></div>', unsafe_allow_html=True)
        if st.button("↺ new conversation", disabled=not conversation.turns, use_container_width=True,
                     key=f"edit_reset_{ontology_id}"):
            conversation.reset()
            st.rerun()
    if not conversation.turns:
        st.caption(
            "E.g. “review the class hierarchy and point out what looks wrong”, “merge Vehicle and Car”, "
            "“the definition of X is too vague — rewrite it from the sources”, “add that a contract is signed "
            "by a party”. The agent proposes; nothing changes until you apply."
        )

    for i, turn in enumerate(conversation.turns):
        with st.chat_message("user"):
            st.write(turn.request)
        with st.chat_message("assistant"):
            st.markdown(turn.answer or "_(empty answer)_")
            if turn.changes:
                _render_turn_changes(conversation, turn, i, job_id, model, busy)
            if turn.tool_log:
                with st.expander(f"what the agent looked at ({len(turn.tool_log)} tool calls)"):
                    st.code("\n".join(turn.tool_log), language=None)

    request = st.chat_input("ask for a review or a change…", key=f"edit_ask_{ontology_id}")
    if not request:
        return
    if not _api_key_for(model):
        st.warning(f"Set {_missing_key_env(model)} to use the editing agent with `{model}`.")
        return
    with st.chat_message("user"):
        st.write(request)
    with st.status("reviewing the ontology…", expanded=True) as status:
        qdrant_url = f"http://{sb.qdrant_host}:{sb.qdrant_port}"
        sources = ChunkSources(
            store.client, chunk_collections_for(ontology_job_store(), qdrant_col, ontology_id),
            get_embedder(sb.selected_device).encode_query,
        )

        async def run() -> None:
            async with olaf_for(qdrant_url=qdrant_url, collection=qdrant_col, ontology_id=ontology_id,
                                seed_ids=build_seed_ids(ontology_job_store(), qdrant_col, ontology_id),
                                log=status.write) as session:
                await edit_ask(session, conversation, request, sources=sources, model=model,
                               api_key=_api_key_for(model), log=status.write)

        try:
            with record_llm_impacts(session_llm_calls("ontology_building").append):
                asyncio.run(run())
        except Exception as e:  # noqa: BLE001
            status.update(label="failed", state="error")
            st.error(f"The editing agent failed: {e}")
            return
        status.update(label="done", state="complete")
    st.rerun()


def _render_edit_info(job: dict) -> None:
    """An edited ontology: where it was copied from, the copy run, and the chat to modify it."""
    with st.container(border=True):
        st.markdown("#### ✏️ Edited ontology")
        st.caption(f"Copy of **{_ontology_label(job['options']['source'])}**, modified in the chat below. "
                   "Not extended by builds: also refine it with the reasoning below.")
        _render_job_status("edit")
        if job["status"] == "done":
            _render_edit_chat(job["id"])


_merge_job = ontology_job_store().latest_job_for(qdrant_col, "merge", ontology_id)
_edit_job = ontology_job_store().latest_job_for(qdrant_col, "edit", ontology_id)
if _ontology_choice == _NEW_ONTOLOGY and _new_mode == "merge":
    _render_merge_form()
elif _ontology_choice == _NEW_ONTOLOGY and _new_mode == "edit":
    _render_edit_form()
elif _merge_job:
    _render_merge_info(_merge_job)
elif _edit_job:
    _render_edit_info(_edit_job)
else:
    _render_build()

st.markdown("---")

# ── Results: raw Turtle + navigable graph ───────────────────────────────

ttl_file = ttl_path_for(qdrant_col, ontology_id)

# Oxigraph is the source of truth; the on-disk .ttl (written by the build
# runner) is only a fallback when Oxigraph is unreachable.
ttl = _oxigraph_ttl(ontology_id, oxigraph_url())
if ttl is None and os.path.exists(ttl_file):
    with open(ttl_file, encoding="utf-8") as f:
        ttl = f.read()

def _render_reasoning() -> None:
    """Launch the reasoning agent on the built ontology, and restore a pre-reasoning backup."""
    with st.container(border=True):
        st.markdown("#### 🧠 Reasoning")
        st.caption(
            "Curates the ontology with the Pellet OWL reasoner and an agent working from the source chunks: "
            "merges duplicate classes, repairs logical problems (inconsistency, unsatisfiable classes, "
            "subclass cycles, domain/range violations, untyped individuals, unknown terms, orphans), "
            "declares disjoint sibling classes, then reviews what the ontology entails and writes it in, "
            "marked as inferred. The ontology is backed up before the first change."
        )
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            reasoning_model = st.selectbox("model (tool-calling)", ONTOLOGY_TOOLCALL_MODELS, key="reasoning_model")
        with col_r2:
            max_rounds = st.number_input(
                "max rounds", min_value=1, max_value=10, value=3,
                help="Check → fix → check again, up to this many times. The run stops early when "
                     "nothing is left or a round changed nothing.",
            )
        col_o1, col_o2 = st.columns(2)
        with col_o1:
            dedup = st.checkbox(
                "merge duplicates", value=True,
                help="First, pairs of classes with near-identical labels/definitions are reviewed: merge or "
                     "keep. Needs OLAF's concept embeddings; skipped otherwise.",
            )
            fix_orphans = st.checkbox(
                "also connect orphans", value=True,
                help="Classes and individuals with no relation to the rest of the ontology — connected only "
                     "when the source text says explicitly what they are.",
            )
            enrich = st.checkbox(
                "declare disjoint classes", value=True,
                help="Once the ontology is consistent, sibling classes that can never share an instance are "
                     "declared disjoint — what lets the reasoner detect contradictions. Checked again afterwards.",
            )
        with col_o2:
            infer = st.checkbox(
                "materialize inferences", value=True,
                help="Once the ontology is consistent, what it entails but doesn't assert (indirect "
                     "superclasses, inherited types, consequences of domains/ranges…) is written in, "
                     "marked as inferred. Needs the OWL reasoner (Java).",
            )
            review = st.checkbox(
                "review inferences first", value=True, disabled=not infer,
                help="The agent reads each new inference with why it holds: an absurd one reveals a wrong "
                     "axiom, which it fixes before anything is written. Unticked, inferences are written as is.",
            )

        reasoning_seeds = build_seed_ids(ontology_job_store(), qdrant_col, ontology_id)
        st.caption(
            f"seeds (from the last build): {', '.join(reasoning_seeds)}" if reasoning_seeds
            else "seeds: none (the last build used no seed ontology)"
        )

        latest = ontology_job_store().latest_job_for(qdrant_col, ontology_id=ontology_id)
        busy = latest is not None and latest["status"] in ("running", "pending")
        if not _api_key_for(reasoning_model):
            st.warning(f"Set {_missing_key_env(reasoning_model)} to run the reasoning agent with `{reasoning_model}`.")
        elif st.button("▶ launch reasoning", type="primary", disabled=busy,
                       help="A job is already running for this ontology." if busy else None):
            job_id = str(uuid.uuid4())
            ontology_job_store().create_job(
                job_id=job_id,
                collection=qdrant_col,
                ontology_id=ontology_id,
                doc_filenames=[],
                llm_provider=model_provider(reasoning_model),
                llm_model=reasoning_model,
                job_type="reasoning",
                options={
                    "max_rounds": int(max_rounds), "fix_orphans": fix_orphans, "dedup": dedup,
                    "enrich_disjointness": enrich, "infer": infer, "review_inferences": infer and review,
                },
            )
            _ontology_job_runner(sb.qdrant_host, sb.qdrant_port).submit(job_id)
            _activate_job(job_id, "reasoning")
            st.rerun()

        _render_job_status("reasoning")

        backups = list_backups(qdrant_col, ontology_id)
        if backups:
            with st.expander(f"backups before reasoning or chat edits ({len(backups)})"):
                labels = {
                    f"{b.stem[:4]}-{b.stem[4:6]}-{b.stem[6:8]} {b.stem[9:11]}:{b.stem[11:13]}:{b.stem[13:15]}": b
                    for b in backups
                }
                choice = st.selectbox("backup", list(labels))
                backup_ttl = labels[choice].read_text(encoding="utf-8")
                col_b1, col_b2 = st.columns(2)
                with col_b1:
                    st.download_button(
                        "download .ttl", backup_ttl.encode("utf-8"),
                        file_name=f"{ontology_id}-{labels[choice].stem}.ttl", mime="text/turtle",
                        use_container_width=True,
                    )
                with col_b2:
                    if st.button("↺ restore this backup", disabled=busy, use_container_width=True):
                        try:
                            restore_oxigraph_graph(ontology_id, backup_ttl, oxigraph_url())
                        except Exception as err:  # noqa: BLE001
                            st.error(f"Restore failed: {err}")
                        else:
                            # Keep the on-disk fallback copy in step with Oxigraph.
                            os.makedirs(os.path.dirname(ttl_file), exist_ok=True)
                            with open(ttl_file, "w", encoding="utf-8") as f:
                                f.write(backup_ttl)
                            _oxigraph_ttl.clear()
                            st.session_state["ontology_restore_flash"] = f"Ontology restored to the backup of {choice}."
                            st.rerun()
                st.caption("Restoring replaces the ontology graph in Oxigraph with the backup.")
        if flash := st.session_state.pop("ontology_restore_flash", None):
            st.success(flash)


if ttl:
    _render_reasoning()

    tab_raw, tab_graph = st.tabs(["🧬 raw RDF/OWL", "🕸 graph view"])

    with tab_raw:
        st.code(ttl, language="turtle")
        st.download_button(
            "download .ttl", ttl.encode("utf-8"),
            file_name=f"{ontology_id}.ttl", mime="text/turtle",
        )

    with tab_graph:
        show_inferred = st.toggle(
            "show inferences", value=True,
            help="Relations materialized by the reasoning step, drawn dotted.",
        )
        try:
            st.components.v1.html(_pyvis_graph_html(ttl, show_inferred), height=850, scrolling=True)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not render the graph view: {e}")
else:
    empty_state("🧬", "This ontology has no content yet — launch a build or a merge above.")


# ── LLM impacts footer ────────────────────────────────────────────────

@st.fragment(run_every=5.0)
def _render_llm_impacts() -> None:
    """This session's discovery requests plus those of the jobs shown on the page — the
    build and the reasoning run (refreshed while they run)."""
    calls = list(session_llm_calls("ontology_building"))
    for job_type in _JOB_KINDS:
        if job_id := _job_to_show(job_type):
            calls += [LLMCallImpact.from_dict(d) for d in ontology_job_store().get_llm_calls(job_id)]
    calls.sort(key=lambda c: c.timestamp)
    render_llm_impacts_footer(calls, key="ontology_building")


_render_llm_impacts()
