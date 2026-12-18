"""Ingestion jobs: where their files go and how they are submitted.

Every path built here is under the user's own directory: names typed by the
user or sent by their browser are reduced to single, safe path segments first.
"""
from __future__ import annotations

import os
import re
import threading
import uuid
from collections.abc import Iterable
from typing import BinaryIO

from cogmaps.services.resources import USER_DATA_DIR, job_runner, job_store

DOWNLOADED_CORPUS_DIR = "downloaded_corpus"

# Formats accepted by the upload form (lower-case extensions, without the dot).
SUPPORTED_UPLOAD_EXTENSIONS = ("pdf", "docx", "xlsx", "csv", "pptx", "txt", "md")

# A collection's display name, as typed for a new one: what Qdrant and the
# per-collection folders accept, without surprises.
COLLECTION_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$"

_COPY_CHUNK = 1024 * 1024
_submit_lock = threading.Lock()


class IngestError(Exception):
    """An ingestion that can't start; ``reason`` is ``busy``, ``too_large``,
    ``unsupported_format`` or ``no_history``."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def safe_path_component(name: str) -> str:
    """Reduce a value to something safe to embed as a filesystem path segment.

    A collection name (typed by the user, or read back from an existing Qdrant
    collection) is never a full path, but a name containing ``/`` or ``..``
    would otherwise let ``os.path.join``/f-string interpolation escape the
    intended user/collection directory.
    """
    name = re.sub(r"[\\/]", "_", (name or "").strip())
    if not name or set(name) <= {"."}:
        name = "collection"
    return name


def safe_upload_filename(name: str) -> str:
    """Reduce a client-supplied filename to a bare basename with no path components.

    An uploaded file's name comes straight from the multipart request and is not
    trustworthy; this guards against a crafted name like
    ``../../../etc/cron.d/x`` being used to write files outside the upload directory.
    """
    name = os.path.basename((name or "").replace("\\", "/")).strip()
    if not name or set(name) <= {"."}:
        name = f"unnamed_{uuid.uuid4().hex[:8]}"
    return name


def _user_dir(username: str, *parts: str) -> str:
    path = os.path.join(USER_DATA_DIR, safe_path_component(username), *parts)
    os.makedirs(path, exist_ok=True)
    return path


def history_file_path(username: str, qdrant_collection: str) -> str:
    """The file recording which files of ``qdrant_collection`` were already ingested."""
    return os.path.join(
        _user_dir(username), f"history_{safe_path_component(qdrant_collection)}.txt"
    )


def submit_ingestion_job(
    *,
    username: str,
    qdrant_collection: str,
    directories: bytes,
    device: str,
    qdrant_host: str,
    qdrant_port: int,
) -> str:
    """Queue an ingestion of the directories listed in ``directories`` (one per line).

    Returns the job id, to follow with ``job_store().get_job``/``get_logs``.
    """
    job_id = str(uuid.uuid4())
    dirs_path = os.path.join(_user_dir(username, "jobs"), f"{job_id}.txt")
    with open(dirs_path, "wb") as f:
        f.write(directories)
    job_store().create_job(
        job_id=job_id,
        collection=qdrant_collection,
        directories_file=dirs_path,
        device=device,
        history_file=history_file_path(username, qdrant_collection),
    )
    job_runner(qdrant_host, qdrant_port).submit(job_id)
    return job_id


def submit_exclusive_job(**kwargs) -> str:
    """:func:`submit_ingestion_job`, refused (``busy``) while another ingestion into the
    same collection is pending or running: two jobs would write to it at once."""
    with _submit_lock:
        if job_store().has_active_job(kwargs["qdrant_collection"]):
            raise IngestError("busy", "An ingestion into this collection is already running.")
        return submit_ingestion_job(**kwargs)


def unsupported_uploads(filenames: Iterable[str]) -> list[str]:
    """The filenames whose extension the upload form doesn't accept."""
    return [
        name for name in filenames
        if os.path.splitext(name)[1].lower().lstrip(".") not in SUPPORTED_UPLOAD_EXTENSIONS
    ]


def save_upload_streams(
    username: str, collection_name: str, files: Iterable[tuple[str, BinaryIO]], max_bytes: int,
) -> str:
    """Like :func:`save_uploads`, from file objects copied in chunks, up to ``max_bytes``
    in all: past that, the files written by this call are removed and ``too_large`` raised.
    """
    upload_dir = _user_dir(username, "uploads", safe_path_component(collection_name))
    written: list[str] = []
    total = 0
    try:
        for name, stream in files:
            path = os.path.join(upload_dir, safe_upload_filename(name))
            written.append(path)
            with open(path, "wb") as fh:
                while chunk := stream.read(_COPY_CHUNK):
                    total += len(chunk)
                    if total > max_bytes:
                        raise IngestError(
                            "too_large", f"The upload exceeds {max_bytes // (1024 * 1024)} MB.",
                        )
                    fh.write(chunk)
    except BaseException:
        for path in written:
            if os.path.exists(path):
                os.remove(path)
        raise
    return upload_dir


def history_content(username: str, qdrant_collection: str) -> bytes | None:
    """The directories already ingested into the collection by ``username`` (one per line),
    to resume an interrupted ingestion; ``None`` when there are none."""
    path = history_file_path(username, qdrant_collection)
    try:
        with open(path, "rb") as f:
            content = f.read()
    except OSError:
        return None
    return content if content.strip() else None


def save_uploads(username: str, collection_name: str, files: Iterable[tuple[str, bytes]]) -> str:
    """Write uploaded ``(filename, content)`` pairs to the user's upload folder for a collection.

    Returns that folder, to pass to :func:`submit_ingestion_job`.
    """
    upload_dir = _user_dir(username, "uploads", safe_path_component(collection_name))
    for name, content in files:
        with open(os.path.join(upload_dir, safe_upload_filename(name)), "wb") as fh:
            fh.write(content)
    return upload_dir


def download_dir_for(username: str, collection_name: str) -> str:
    """Where a remote source (Google Drive, SharePoint) is downloaded before ingestion.

    Under ``downloaded_corpus/``: the job runner deletes it once ingestion succeeds.
    """
    user_corpus = os.path.join(DOWNLOADED_CORPUS_DIR, safe_path_component(username))
    os.makedirs(user_corpus, exist_ok=True)
    return os.path.join(user_corpus, safe_path_component(collection_name))


def parse_gdrive_folder_id(value: str) -> str:
    """The folder id from a Google Drive folder URL, or ``value`` itself if it is already an id."""
    m = re.search(r"folders/([a-zA-Z0-9_-]+)", value or "")
    return m.group(1) if m else (value or "").strip()
