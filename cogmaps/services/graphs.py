"""Exploring a collection as a graph: what the Explore graphs page shows and lets download.

Framework-independent. :func:`explore` runs :class:`~cogmaps.graph.explorer.GraphExplorer`
and returns its data along with the files it wrote, read into memory: a front end can
draw the graphs itself and still offer the files for download.
"""
from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from cogmaps.qdrant.store import QdrantStore
from cogmaps.services.resources import get_embedder, load_nlp
from cogmaps.services.settings import UserSettings

if TYPE_CHECKING:
    from cogmaps.graph.explorer import ExplorerArtifacts

# GraphExplorer (torch, spaCy, pandas, matplotlib, pyvis…) is imported on first use,
# not with the web API: importing it takes minutes on a cold disk.

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DownloadFile:
    filename: str
    media_type: str
    content: bytes


@dataclass
class Exploration:
    """An exploration's data, and its files by kind (only those that were produced)."""
    artifacts: ExplorerArtifacts
    files: dict[str, DownloadFile] = field(default_factory=dict)


class GraphError(Exception):
    """Exploring failed; the message is safe to show to the user."""


def explore(settings: UserSettings, collection: str, prompt: str, label: str) -> Exploration:
    """Build the knowledge and methods graphs of ``collection`` around ``prompt``.

    ``label`` is the collection's name as its owner sees it, for the analysis file's name.
    """
    from cogmaps.graph.explorer import GraphExplorer

    store = QdrantStore(settings.qdrant_host, settings.qdrant_port)
    try:
        with tempfile.TemporaryDirectory(prefix="cogmaps-graph-") as tmp:
            explorer = GraphExplorer(load_nlp(), store=store, embedder=get_embedder(settings.device))
            artifacts = explorer.explore(collection, prompt, output_dir=tmp)
            files = _read_files(artifacts, label)
    except Exception as e:
        logger.exception("Graph exploration failed for collection %r", collection)
        raise GraphError(f"Building the graph failed: {e}") from e
    return Exploration(artifacts=artifacts, files=files)


def _read_files(artifacts: ExplorerArtifacts, label: str) -> dict[str, DownloadFile]:
    """The files the explorer wrote, before their folder is removed."""
    files: dict[str, DownloadFile] = {}
    on_disk = {
        "graph_html": (artifacts.graph_html, "text/html; charset=utf-8"),
        "methods_html": (artifacts.methods_html, "text/html; charset=utf-8"),
        "eigenvalues_png": (artifacts.eigenvalue_png, "image/png"),
        "data_xlsx": (artifacts.excel_path,
                      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    }
    for kind, (path, media_type) in on_disk.items():
        if path and os.path.isfile(path):
            with open(path, "rb") as f:
                files[kind] = DownloadFile(os.path.basename(path), media_type, f.read())
    files["analysis_txt"] = DownloadFile(
        f"analysis_{label}.txt", "text/plain; charset=utf-8", artifacts.summary_text.encode("utf-8"),
    )
    return files
