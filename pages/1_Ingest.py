"""Ingest page — local directories, Google Drive, SharePoint."""
from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Callable

import streamlit as st

from cogmaps.config import ocr_available, sharepoint_credentials
from cogmaps.qdrant.store import QdrantStore
from cogmaps.services.ingest import (
    SUPPORTED_UPLOAD_EXTENSIONS,
    download_dir_for,
    history_file_path,
    parse_gdrive_folder_id,
    save_uploads,
    submit_ingestion_job,
)
from cogmaps.services.resources import job_store
from cogmaps.ui.auth import (
    check_password,
    current_user,
    get_user_token_path,
    is_admin,
    list_visible_collections,
    public_qdrant_name_for,
    qdrant_collection_for,
)
from cogmaps.ui.components import (
    clear_collection_caches,
    empty_state,
    info_box,
    metric_card,
    render_sidebar,
    section_header,
)
from cogmaps.ui.styles import apply_global_styles, badge

logger = logging.getLogger(__name__)

try:
    from google.auth.exceptions import RefreshError

    from cogmaps.connectors.gdrive import GDriveClient
    GDRIVE_AVAILABLE = True
except ImportError:
    GDRIVE_AVAILABLE = False

    class RefreshError(Exception):
        pass

try:
    from cogmaps.connectors.sharepoint import SharePointClient
    SHAREPOINT_AVAILABLE = True
except ImportError:
    SHAREPOINT_AVAILABLE = False


# ── Page setup ────────────────────────────────────────────────────────

apply_global_styles()
if not check_password():
    st.stop()
sb = render_sidebar()

section_header("/enrich corpus/", "build your corpus")

if not sb.is_connected:
    empty_state("⚡", "Qdrant is offline. Start it with <code>docker-compose up -d</code> and refresh.")
    st.stop()

store = QdrantStore(sb.qdrant_host, sb.qdrant_port)
_visible = list_visible_collections(store.list_collections())
# For ingestion, non-admins can only write to their own private collections.
_editable = _visible if is_admin() else [(label, q) for label, q in _visible if not label.startswith("[public] ")]
existing_col_labels = [label for label, _ in _editable]
existing_col_map = dict(_editable)

# ── Source & collection selection ─────────────────────────────────────
col_src, col_mode = st.columns(2)
with col_src:
    sources = ["Local Directories"]
    if GDRIVE_AVAILABLE:
        sources.append("Google Drive")
    if SHAREPOINT_AVAILABLE:
        sources.append("SharePoint")
    ingestion_source = st.radio("source", sources, horizontal=True)
with col_mode:
    mode_options = ["Create New", "Select Existing"]
    mode = st.radio("collection mode", mode_options, horizontal=True)

if mode == "Select Existing" and not existing_col_labels:
    st.warning("No existing collections — falling back to **Create New**.")
    mode = "Create New"

if mode == "Select Existing":
    selected_label = st.selectbox("target collection", existing_col_labels, key="add_col_sel")
    qdrant_col_name = existing_col_map[selected_label]
    collection_name = selected_label
    pt_count, vec_size = store.collection_stats(qdrant_col_name)
    if pt_count is not None:
        c1, c2, c3 = st.columns(3)
        c1.markdown(metric_card("vectors stored", f"{pt_count:,}", "in this collection"),
                    unsafe_allow_html=True)
        c2.markdown(metric_card("vector dims", str(vec_size), "intfloat/multilingual-e5-base"),
                    unsafe_allow_html=True)
        c3.markdown(metric_card("index status", "active", "cosine distance",
                                value_style="font-size:1.3rem;color:#3d7a4a"),
                    unsafe_allow_html=True)
else:
    collection_name = st.text_input("new collection name", "eigenmind_collection")
    is_public_new = is_admin() and st.checkbox(
        "Public collection (visible to all users)", value=False, key="is_public_col"
    )
    qdrant_col_name = (
        public_qdrant_name_for(collection_name) if is_public_new
        else qdrant_collection_for(collection_name)
    )

st.markdown("---")
ocr_html = (badge("semantic_bridge", text="✓ OCR active")
            if ocr_available()
            else badge("sim", text="⚠ OCR inactive — check dependencies & TESSDATA_PREFIX"))
st.markdown(f"<p>{ocr_html}</p>", unsafe_allow_html=True)

history_file = history_file_path(current_user(), qdrant_col_name)


# ── Job helpers ───────────────────────────────────────────────────────

def _submit_job(dirs_content: bytes) -> str:
    """Queue an ingestion of the listed directories into the selected collection; return job_id."""
    return submit_ingestion_job(
        username=current_user(),
        qdrant_collection=qdrant_col_name,
        directories=dirs_content,
        device=sb.selected_device,
        qdrant_host=sb.qdrant_host,
        qdrant_port=sb.qdrant_port,
    )


def _activate_job(job_id: str) -> None:
    st.session_state["active_job_id"] = job_id
    st.session_state.pop("log_cursor", None)
    st.session_state.pop("log_buffer", None)


# ── Job status fragment (auto-refreshes every 2 s while a job is active) ──

@st.fragment(run_every=2.0)
def _render_job_status() -> None:
    job_id = st.session_state.get("active_job_id")
    if not job_id:
        return
    job = job_store().get_job(job_id)
    if not job:
        return

    st.markdown("---")
    status = job["status"]
    icons = {"pending": "⏳", "running": "⚙️", "done": "✅", "failed": "❌"}
    st.markdown(f"**{icons.get(status, '·')} ingestion job** — `{status}`")

    cur, tot = job["progress_current"], job["progress_total"]
    if tot > 0:
        st.progress(min(cur / tot, 1.0))
        st.caption(f"file {cur} / {tot}")
    elif status == "running":
        st.progress(0)

    # Stream new log lines incrementally
    last_rowid = st.session_state.get("log_cursor", 0)
    new_entries = job_store().get_logs(job_id, after_rowid=last_rowid)
    if new_entries:
        rowids, messages = zip(*new_entries, strict=True)
        st.session_state["log_cursor"] = rowids[-1]
        buf = st.session_state.get("log_buffer", "")
        st.session_state["log_buffer"] = buf + "\n".join(messages) + "\n"

    buf = st.session_state.get("log_buffer", "")
    if buf:
        with st.expander("processing log", expanded=(status == "running")):
            st.code(buf.strip(), language=None)

    if status == "done":
        # Once per job: the fragment reruns every 2 s and would otherwise keep
        # emptying the caches every other page reads.
        if st.session_state.get("caches_cleared_for_job") != job_id:
            clear_collection_caches()
            st.session_state["caches_cleared_for_job"] = job_id
        st.success("Ingestion complete!")
    elif status == "failed":
        st.error("Ingestion failed — see the processing log.")


# Reconnect banner: if a job is already running for this collection but this
# session has no active_job_id (e.g. user reconnected after a tab closure),
# offer to reattach to the running job.
if "active_job_id" not in st.session_state:
    latest = job_store().latest_job_for(qdrant_col_name)
    if latest and latest["status"] in ("running", "pending"):
        st.info(
            f"An ingestion is already running for **{collection_name}** "
            f"(started {latest['created_at'][:16]})."
        )
        if st.button("monitor this job"):
            _activate_job(latest["id"])
            st.rerun()

st.markdown("---")


# ── Remote download helper ────────────────────────────────────────────

def _remote_download_and_ingest(downloader: Callable[[str], None]) -> None:
    """Download from a remote source (sync, with live feedback), then submit ingestion as a background job."""
    download_dir = download_dir_for(current_user(), collection_name)

    downloader(download_dir)

    job_id = _submit_job(download_dir.encode("utf-8"))
    _activate_job(job_id)
    st.info("Download complete — ingestion is running in the background.")
    st.rerun()


# ══ LOCAL DIRECTORIES ══════════════════════════════════════════════════
if ingestion_source == "Local Directories":
    _SUPPORTED_EXTS = list(SUPPORTED_UPLOAD_EXTENSIONS)
    _FORMATS_NOTE = "Supported formats: PDF, DOCX, XLSX, CSV, PPTX, TXT, MD."

    _local_mode_options = ["Upload files"]
    if is_admin():
        # "Paths file" and "Folder path" both let the caller point at arbitrary
        # server-side directories — restricted to admins since a non-admin
        # could otherwise ingest (and later read back via chat/analysis) any
        # file readable by the app process, e.g. another user's data.
        _local_mode_options = ["Paths file (.txt)", *_local_mode_options, "Folder path"]
    local_mode = st.radio(
        "input mode",
        _local_mode_options,
        horizontal=True,
        key="local_mode",
    )

    if local_mode == "Paths file (.txt)":
        if not is_admin():
            st.error("Paths-file ingestion is restricted to administrators.")
            st.stop()
        info_box(
            "Upload a <code>.txt</code> file with one directory path per line. "
            f"{_FORMATS_NOTE} "
            "Duplicate files already in the collection are automatically skipped."
        )
        uploaded = st.file_uploader("directories.txt", type=["txt"])
        if st.button("▶ start embedding", type="primary"):
            if uploaded is not None and collection_name:
                try:
                    job_id = _submit_job(uploaded.getvalue())
                    _activate_job(job_id)
                    st.rerun()
                except Exception as e:  # noqa: BLE001
                    st.error(f"Failed to submit job: {e}")
            else:
                st.warning("Provide both a directories.txt file and a collection name.")

    elif local_mode == "Upload files":
        info_box(
            f"Drop one or more files to index directly. {_FORMATS_NOTE} "
            "Duplicate files already in the collection are automatically skipped."
        )
        uploaded_files = st.file_uploader(
            "files",
            type=_SUPPORTED_EXTS,
            accept_multiple_files=True,
        )
        if st.button("▶ start embedding", type="primary"):
            if uploaded_files and collection_name:
                try:
                    upload_dir = save_uploads(
                        current_user(), collection_name,
                        ((uf.name, uf.getvalue()) for uf in uploaded_files),
                    )
                    job_id = _submit_job(upload_dir.encode("utf-8"))
                    _activate_job(job_id)
                    st.rerun()
                except Exception as e:  # noqa: BLE001
                    st.error(f"Failed to submit job: {e}")
            else:
                st.warning("Drop at least one file and provide a collection name.")

    elif local_mode == "Folder path":
        if not is_admin():
            st.error("Folder path ingestion is restricted to administrators.")
            st.stop()
        info_box(
            f"Enter the path to a local folder. All supported files inside will be indexed recursively. {_FORMATS_NOTE} "
            "Duplicate files already in the collection are automatically skipped."
        )
        folder_path = st.text_input("folder path", placeholder="/path/to/your/documents")
        if st.button("▶ start embedding", type="primary"):
            if folder_path and collection_name:
                if not os.path.isdir(folder_path):
                    st.error(f"'{folder_path}' is not a valid directory.")
                else:
                    try:
                        job_id = _submit_job(folder_path.encode("utf-8"))
                        _activate_job(job_id)
                        st.rerun()
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Failed to submit job: {e}")
            else:
                st.warning("Provide a folder path and a collection name.")

    if os.path.exists(history_file):
        st.markdown("---")
        st.markdown(f"**Found progress history for '{collection_name}'**")
        if st.button("↺ resume embedding from history", type="secondary"):
            try:
                with open(history_file, "rb") as f:
                    job_id = _submit_job(f.read())
                _activate_job(job_id)
                st.rerun()
            except Exception as e:  # noqa: BLE001
                st.error(f"Failed to submit resume job: {e}")

# ══ GOOGLE DRIVE ═══════════════════════════════════════════════════════
elif ingestion_source == "Google Drive":
    if not GDRIVE_AVAILABLE:
        st.error("Missing Google Drive libraries.")
        st.code("pip install google-api-python-client google-auth-httplib2 google-auth-oauthlib")
    else:
        gdrive_auth_mode = st.radio(
            "auth mode",
            ["Local (OAuth Client ID)", "Remote VM (Service Account)"],
            horizontal=True,
        )
        gdrive_folder_id = st.text_input(
            "Google Drive Folder ID",
            help="Paste the folder URL or just the ID from it.",
        )

        if gdrive_auth_mode == "Local (OAuth Client ID)":
            secrets_file = st.file_uploader("client_secrets.json", type=["json"])
            if st.button("↺ reset credentials"):
                st.session_state.pop("gdrive_client", None)
                if os.path.exists(get_user_token_path()):
                    os.remove(get_user_token_path())
                st.success("Credentials cleared.")
                st.rerun()
        else:
            secrets_file = st.file_uploader("service_account.json", type=["json"])
            info_box("Share the Drive folder with your service account email (Viewer).")

        if st.button("▶ download & embed", type="primary"):
            gdrive_folder_id = parse_gdrive_folder_id(gdrive_folder_id)

            if gdrive_folder_id and secrets_file and collection_name:
                secrets_content = secrets_file.getvalue()
                with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
                    f.write(secrets_content)
                    secrets_path = f.name

                try:
                    js_data = json.loads(secrets_content.decode("utf-8"))
                    is_service_account = js_data.get("type") == "service_account"
                    gdrive: GDriveClient | None = st.session_state.get("gdrive_client")

                    if not gdrive or is_service_account:
                        st.info("Authenticating with Google Drive…")
                        if is_service_account:
                            st.write("✨ Service Account detected.")
                            gdrive = GDriveClient.from_service_account(secrets_path)
                        else:
                            st.write("✨ OAuth Client ID detected.")
                            gdrive = GDriveClient.from_oauth(secrets_path, token_path=get_user_token_path())
                            st.session_state["gdrive_client"] = gdrive

                    dl_log = st.empty()

                    def _download(dest: str) -> None:
                        gdrive.download_folder(gdrive_folder_id, dest,
                                               log_callback=lambda msg: dl_log.text(msg))

                    _remote_download_and_ingest(_download)
                except RefreshError:
                    st.error("Token expired. Clearing credentials — click the button again.")
                    st.session_state.pop("gdrive_client", None)
                    if os.path.exists(get_user_token_path()):
                        os.remove(get_user_token_path())
                except Exception as e:  # noqa: BLE001
                    st.error(f"Error: {e}")
                    logger.exception("Google Drive ingestion failed")
                finally:
                    if os.path.exists(secrets_path):
                        os.remove(secrets_path)
            else:
                st.warning("Provide folder ID, secrets file, and collection name.")

# ══ SHAREPOINT ═════════════════════════════════════════════════════════
elif ingestion_source == "SharePoint":
    if not SHAREPOINT_AVAILABLE:
        st.error("Missing SharePoint library.")
        st.code("pip install Office365-REST-Python-Client")
    else:
        site_url = st.text_input("SharePoint Site URL")
        folder_url = st.text_input("Folder Server Relative URL", "/sites/YourSite/Shared Documents/MyFolder")

        default_id, default_secret = sharepoint_credentials()
        # The org-wide default secret must never be written into the page's HTML
        # for non-admins — a `value=` on a password input is still readable via
        # devtools. Non-admins see blank fields and the server falls back to the
        # env default at submit time if they leave them empty.
        col_a, col_b = st.columns(2)
        with col_a:
            client_id = st.text_input(
                "Client ID", value=default_id if is_admin() else "",
                placeholder=None if is_admin() else "(using organization default)",
            )
        with col_b:
            client_secret = st.text_input(
                "Client Secret", value=default_secret if is_admin() else "", type="password",
                placeholder=None if is_admin() else "(using organization default)",
            )

        if st.button("▶ download & embed", type="primary"):
            effective_client_id = client_id or default_id
            effective_client_secret = client_secret or default_secret
            if all([site_url, folder_url, effective_client_id, effective_client_secret, collection_name]):
                try:
                    st.info("Authenticating with SharePoint…")
                    sp = SharePointClient.from_credentials(site_url, effective_client_id, effective_client_secret)
                    sp_log = st.empty()

                    def _download(dest: str) -> None:
                        sp.download_folder(folder_url, dest,
                                           log_callback=lambda msg: sp_log.text(msg))

                    _remote_download_and_ingest(_download)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Error: {e}")
                    logger.exception("SharePoint ingestion failed")
            else:
                st.warning("Fill in all SharePoint fields.")


# Rendered last so the job's progress and log appear below the start button.
_render_job_status()
