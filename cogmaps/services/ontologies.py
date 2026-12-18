"""Exploring built ontologies: listing them, exporting them, and querying them in SPARQL.

An ontology is the named graph ``urn:olaf:{id}`` of a collection (see
:func:`cogmaps.ontology.olaf_config.collection_ontology_ids`): access to it is
access to its collection. A user's SPARQL query only sees that graph, never
the rest of Oxigraph, and can't make Oxigraph call another server.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from cogmaps.config import oxigraph_url
from cogmaps.ontology.olaf_config import collection_ontology_ids, ontology_name_of
from cogmaps.ontology.oxigraph_client import SparqlError, export_graph_ttl, run_query
from cogmaps.services import backend
from cogmaps.services.cache import ttl_cache

# Rows and Turtle returned by one query: enough to read, not to copy an ontology out
# (the Turtle export does that).
MAX_ROWS = 1000
MAX_TURTLE_CHARS = 1_000_000

# Strings, IRIs and comments, blanked before looking for keywords in a query.
_STRINGS = re.compile(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'')
_IRIS = re.compile(r"<[^<>\"{}|^`\\\s]*>")
_COMMENTS = re.compile(r"#[^\n]*")
_SERVICE = re.compile(r"\bSERVICE\b", re.IGNORECASE)


class OntologyError(Exception):
    """``reason`` is ``query_refused``, ``query_failed`` or ``export_failed``."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass
class OntologyRef:
    collection: str
    id: str
    # "" for the collection's default ontology.
    name: str

    @property
    def graph(self) -> str:
        return f"urn:olaf:{self.id}"


@dataclass
class QueryResult:
    # "table" (SELECT), "boolean" (ASK) or "graph" (CONSTRUCT, DESCRIBE: Turtle).
    kind: str
    variables: list[str] = field(default_factory=list)
    # One {variable: {"type", "value", ...}} per row, as in SPARQL JSON results.
    rows: list[dict[str, dict]] = field(default_factory=list)
    boolean: bool | None = None
    turtle: str = ""
    truncated: bool = False


def collection_ontologies(collection: str) -> list[OntologyRef]:
    """The collection's built ontologies, the default one first (cached graph list)."""
    return [
        OntologyRef(collection=collection, id=oid, name=ontology_name_of(collection, oid))
        for oid in collection_ontology_ids(collection, backend.oxigraph_graphs())
    ]


def find_ontology(collection: str, ontology_id: str) -> OntologyRef | None:
    return next((o for o in collection_ontologies(collection) if o.id == ontology_id), None)


@ttl_cache(ttl=15, max_entries=8)
def turtle(ontology_id: str) -> str:
    """The ontology's triples as Turtle (an ontology being built changes: kept 15 s)."""
    try:
        return export_graph_ttl(oxigraph_url(), f"urn:olaf:{ontology_id}")
    except SparqlError as e:
        raise OntologyError("export_failed", f"The ontology could not be exported: {e}") from e


@ttl_cache(max_entries=8)
def explorer_html(ttl: str, title: str) -> str:
    """The standalone explorer page (search, 1- and 2-hop focus) of an ontology's Turtle."""
    from cogmaps.ontology.explorer_view import build_explorer_html

    return build_explorer_html(ttl, title=title)


def _code_only(query: str) -> str:
    """The query without its strings, IRIs and comments: what keywords can be looked for in."""
    return _COMMENTS.sub(" ", _IRIS.sub(" ", _STRINGS.sub(" ", query)))


def run_sparql(ontology: OntologyRef, query: str) -> QueryResult:
    """Run a read-only query over the ontology's graph only.

    Seed graphs can't be added: Oxigraph takes one graph per query (see
    ``run_query``). ``SERVICE`` is refused: Oxigraph would call the server it names.
    """
    if _SERVICE.search(_code_only(query)):
        raise OntologyError("query_refused", "SERVICE (federated queries) is not allowed here.")
    try:
        kind, payload = run_query(oxigraph_url(), query, graph=ontology.graph)
    except SparqlError as e:
        reason = "query_refused" if "read-only" in str(e) else "query_failed"
        raise OntologyError(reason, str(e)) from e
    if kind == "turtle":
        text = str(payload)
        return QueryResult(kind="graph", turtle=text[:MAX_TURTLE_CHARS], truncated=len(text) > MAX_TURTLE_CHARS)
    assert isinstance(payload, dict)
    if payload.get("boolean") is not None:
        return QueryResult(kind="boolean", boolean=bool(payload["boolean"]))
    bindings = payload.get("results", {}).get("bindings", [])
    return QueryResult(
        kind="table",
        variables=list(payload.get("head", {}).get("vars", [])),
        rows=bindings[:MAX_ROWS],
        truncated=len(bindings) > MAX_ROWS,
    )
