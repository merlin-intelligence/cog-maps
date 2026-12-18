"""Editing a copied ontology by chat: one conversation per session and ontology.

The editing agent (:mod:`cogmaps.ontology.editing_agent`) reads the ontology and its
source chunks, and proposes changes; nothing changes until the user applies some.
Applying backs the ontology up first; the last applied changes can be undone.

Each operation (a request to the agent, applying, undoing) runs in a worker thread,
one at a time per conversation, so that a closed page loses nothing: the page polls
the conversation, its progress messages included. Applying and undoing hold the
ontology (:func:`cogmaps.services.building.writing`): no job starts on it meanwhile.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cogmaps.config import api_key_for_model, oxigraph_url
from cogmaps.services import building
from cogmaps.services.resources import ontology_job_store

if TYPE_CHECKING:
    from cogmaps.core.llm_impacts import LLMCallImpact
    from cogmaps.ontology.editing_agent import EditConversation, EditTurn
    from cogmaps.services.settings import UserSettings

logger = logging.getLogger(__name__)

# Conversations kept per session: the latest ones (one per ontology edited).
MAX_CONVERSATIONS = 5
# Progress messages kept for the page: the current (or last) operation's.
MAX_LOG_LINES = 500

UNDONE_NOTE = ("[The user undid the changes applied after your previous turn: the ontology is back as it "
               "was before them.]")


@dataclass
class Chat:
    """A session's conversation with the editing agent about one ontology."""

    collection: str
    ontology_id: str
    agent: EditConversation | None = None
    # The operation running: "ask", "apply" or "undo".
    running: str | None = None
    # The request being answered, until its turn arrives.
    request: str | None = None
    log: list[str] = field(default_factory=list)
    # Why the last operation failed.
    error: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def turns(self) -> list[EditTurn]:
        return self.agent.turns if self.agent else []

    def undoable(self) -> int | None:
        """The turn whose applied changes can be undone: the last one that applied some."""
        applied = [i for i, turn in enumerate(self.turns) if turn.backup_path]
        return applied[-1] if applied else None


def chat(data: dict[str, Any], collection: str, ontology_id: str) -> Chat:
    """The conversation about the ontology kept in a session's ``data``, new if there is none."""
    chats: dict[tuple[str, str], Chat] = data.setdefault("ontology_edit", {})
    key = (collection, ontology_id)
    found = chats.get(key)
    if found is None:
        found = chats[key] = Chat(collection, ontology_id)
        # The oldest go first, unless they're working.
        for old in [k for k, c in chats.items() if k != key and not c.running]:
            if len(chats) <= MAX_CONVERSATIONS:
                break
            del chats[old]
    return found


def _start(chat_: Chat, operation: str, target: Callable[[], None], *, request: str | None = None) -> None:
    """Run ``target`` in a worker thread as the chat's one running operation."""
    with chat_.lock:
        if chat_.running:
            raise building.BuildError("busy", "The agent is still working: wait for it to finish.")
        chat_.running, chat_.request, chat_.log, chat_.error = operation, request, [], None

    def run() -> None:
        try:
            target()
        except building.BuildError as e:
            chat_.error = str(e)
        except Exception as e:  # noqa: BLE001 — reported to the page
            logger.exception("Ontology edit (%s) failed", operation)
            chat_.error = f"{'The editing agent' if operation == 'ask' else operation.capitalize()} failed: {e}"
        finally:
            with chat_.lock:
                chat_.running, chat_.request = None, None

    threading.Thread(target=run, name=f"ontology-edit-{operation}", daemon=True).start()


def _logger(chat_: Chat) -> Callable[[str], None]:
    def log(message: str) -> None:
        chat_.log.append(message)
        del chat_.log[:-MAX_LOG_LINES]
    return log


def _agent(chat_: Chat) -> EditConversation:
    from cogmaps.ontology.editing_agent import EditConversation

    if chat_.agent is None:
        chat_.agent = EditConversation(chat_.ontology_id)
    return chat_.agent


def _qdrant_url(settings: UserSettings) -> str:
    return f"http://{settings.qdrant_host}:{settings.qdrant_port}"


def _copy_job_id(chat_: Chat) -> str | None:
    """The copy job of the ontology: its log records what the chat changed."""
    job = ontology_job_store().latest_job_for(chat_.collection, "edit", chat_.ontology_id)
    return job["id"] if job else None


def reset(chat_: Chat) -> None:
    """Start the conversation over (the ontology is left as it is)."""
    with chat_.lock:
        if chat_.running:
            raise building.BuildError("busy", "The agent is still working: wait for it to finish.")
        chat_.agent, chat_.error, chat_.log = None, None, []


def discard(chat_: Chat) -> None:
    """Drop the last turn's proposals: the agent is told with the next request."""
    with chat_.lock:
        if chat_.running:
            raise building.BuildError("busy", "The agent is still working: wait for it to finish.")
        if chat_.agent:
            chat_.agent.settle()


def ask(chat_: Chat, request: str, *, settings: UserSettings, record: Callable[[LLMCallImpact], None]) -> None:
    """Send ``request`` to the agent, which answers and proposes changes. Runs in the background."""
    from cogmaps.services.ontology_search import agent_model

    chosen = agent_model(settings)
    if (problem := chosen.problem()) is not None:
        raise building.BuildError(problem.reason, str(problem))
    assert chosen.id is not None
    model = chosen.id

    def run() -> None:
        from cogmaps.core.llm_impacts import record_llm_impacts
        from cogmaps.ontology.editing_agent import ChunkSources, olaf_for
        from cogmaps.ontology.editing_agent import ask as edit_ask
        from cogmaps.ontology.runner import build_seed_ids, chunk_collections_for
        from cogmaps.qdrant.store import QdrantStore
        from cogmaps.services.resources import get_embedder

        store = ontology_job_store()
        log = _logger(chat_)
        sources = ChunkSources(
            QdrantStore(settings.qdrant_host, settings.qdrant_port).client,
            chunk_collections_for(store, chat_.collection, chat_.ontology_id),
            get_embedder(settings.device).encode_query,
        )

        async def go() -> None:
            async with olaf_for(qdrant_url=_qdrant_url(settings), collection=chat_.collection,
                                ontology_id=chat_.ontology_id,
                                seed_ids=build_seed_ids(store, chat_.collection, chat_.ontology_id),
                                log=log) as session:
                await edit_ask(session, _agent(chat_), request, sources=sources, model=model,
                               api_key=api_key_for_model(model), log=log)

        with record_llm_impacts(record):
            asyncio.run(go())

    _start(chat_, "ask", run, request=request)


def apply(chat_: Chat, selected: list[int], *, settings: UserSettings) -> None:
    """Back the ontology up, then apply the selected proposals of the last turn (the others are
    discarded). Runs in the background."""
    turn = chat_.turns[-1] if chat_.turns else None
    if turn is None or not turn.pending:
        raise building.BuildError("invalid_input", "There is no proposed change to apply.")
    if not selected or not set(selected) <= {c.id for c in turn.pending}:
        raise building.BuildError("invalid_input", "Pick changes among those proposed.")
    building.check_free(chat_.collection, chat_.ontology_id)

    def run() -> None:
        from cogmaps.ontology.editing_agent import apply_changes, olaf_for
        from cogmaps.ontology.olaf_config import (
            export_oxigraph_ontology_ttl,
            has_ontology_content,
            save_backup,
        )
        from cogmaps.ontology.runner import build_seed_ids, final_export

        store = ontology_job_store()
        log = _logger(chat_)
        with building.writing(chat_.collection, chat_.ontology_id):
            before = export_oxigraph_ontology_ttl(chat_.ontology_id, oxigraph_url())
            if not has_ontology_content(before):
                raise building.BuildError("apply_failed", "The ontology could not be read to back it up: "
                                                          "nothing was changed.")
            turn.backup_path = str(save_backup(chat_.collection, chat_.ontology_id, before))
            log("Ontology backed up.")

            async def go() -> list:
                async with olaf_for(qdrant_url=_qdrant_url(settings), collection=chat_.collection,
                                    ontology_id=chat_.ontology_id,
                                    seed_ids=build_seed_ids(store, chat_.collection, chat_.ontology_id),
                                    log=log) as session:
                    done = await apply_changes(session, _agent(chat_), turn, selected, log=log)
                    await final_export(session, chat_.ontology_id, log=log, export_cb=lambda ttl: (
                        building.write_ttl_file(chat_.collection, chat_.ontology_id, ttl)))
                    return done

            try:
                done = asyncio.run(go())
            finally:
                building.ontology_changed()
        if job_id := _copy_job_id(chat_):
            for change in done:
                store.append_log(job_id, f"[chat edit] {change.as_note()}")

    _start(chat_, "apply", run)


def undo(chat_: Chat, *, settings: UserSettings) -> None:
    """Put the ontology back as it was before the last applied changes: its graph, and its
    semantic index rebuilt. Runs in the background."""
    index = chat_.undoable()
    if index is None:
        raise building.BuildError("invalid_input", "There are no applied changes to undo.")
    turn = chat_.turns[index]
    building.check_free(chat_.collection, chat_.ontology_id)

    def run() -> None:
        from cogmaps.ontology.editing_agent import restore_and_reindex

        log = _logger(chat_)
        assert turn.backup_path is not None
        backup = Path(turn.backup_path).read_text(encoding="utf-8")
        with building.writing(chat_.collection, chat_.ontology_id):
            log("Restoring the ontology and rebuilding its semantic index…")
            try:
                restore_and_reindex(qdrant_url=_qdrant_url(settings), collection=chat_.collection,
                                    ontology_id=chat_.ontology_id, ttl=backup)
            finally:
                building.ontology_changed()
            building.write_ttl_file(chat_.collection, chat_.ontology_id, backup)
        for change in turn.changes:
            if change.status == "applied":
                change.status = "undone"
        turn.backup_path = None
        _agent(chat_).pending_note = UNDONE_NOTE
        log("Changes undone.")
        if job_id := _copy_job_id(chat_):
            ontology_job_store().append_log(job_id, f"[chat edit] changes of “{turn.request[:80]}” undone.")

    _start(chat_, "undo", run)
