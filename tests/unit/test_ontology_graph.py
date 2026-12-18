"""Unit tests for cogmaps.ontology.graph: Turtle -> classes, individuals and edges to draw."""
from __future__ import annotations

from cogmaps.ontology.graph import extract_subgraph, ontology_graph

_TTL = """
@prefix : <http://olaf.local/ontology#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Vehicle a owl:Class ; rdfs:label "Vehicle" .
:Car a owl:Class ; rdfs:label "Car" ; rdfs:subClassOf :Vehicle .
:Engine a owl:Class ; rdfs:label "Engine" .

:hasEngine a owl:ObjectProperty ; rdfs:label "hasEngine" ;
    rdfs:domain :Car ; rdfs:range :Engine .

:Car :hasEngine :Engine .

:TeslaModel3 a owl:NamedIndividual ; rdfs:label "Tesla Model 3" ; a :Car .

:Car <urn:olaf:extractedFrom> <urn:olaf:chunk:chunk-42> .
"""


def _labels(graph) -> set[str]:
    return {n.label for n in graph.nodes}


def _edges(graph) -> set[tuple[str, str, str, str]]:
    local = {n.id: n.label for n in graph.nodes}
    return {(local.get(e.source, e.source), e.label, local.get(e.target, e.target), e.kind) for e in graph.edges}


def test_ontology_graph_has_classes_individuals_and_edges():
    graph = ontology_graph(_TTL)
    kinds = {n.label: n.kind for n in graph.nodes}
    assert kinds["Vehicle"] == kinds["Car"] == kinds["Engine"] == "class"
    assert kinds["Tesla Model 3"] == "individual"
    edges = _edges(graph)
    assert ("Car", "subClassOf", "Vehicle", "subclass") in edges
    assert ("Car", "hasEngine", "Engine", "relation") in edges


def test_ontology_graph_surfaces_source_chunk_in_details():
    car = next(n for n in ontology_graph(_TTL).nodes if n.label == "Car")
    assert any("chunk-42" in line for line in car.details)


def test_ontology_graph_handles_empty_ontology():
    graph = ontology_graph("")
    assert graph.nodes == [] and graph.edges == []


def test_ontology_graph_renders_schema_domain_range_edges_and_external_parents():
    ttl = """
    @prefix : <http://olaf.local/ontology#> .
    @prefix seed: <http://example.org/ontology#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix skos: <http://www.w3.org/2004/02/skos/core#> .

    :TreasuryBond a owl:Class ;
        rdfs:label "Treasury Bond" ;
        skos:definition "A sovereign bond issued by the Treasury." ;
        skos:altLabel "T-Bond" ;
        rdfs:subClassOf seed:Asset .

    :Yield a owl:Class ;
        rdfs:label "Yield" .

    :hasYield a owl:ObjectProperty ;
        rdfs:label "hasYield" ;
        rdfs:domain :TreasuryBond ;
        rdfs:range :Yield .
    """
    graph = ontology_graph(ttl)
    # The parent seed class is drawn as a node.
    assert {"Asset", "Treasury Bond", "Yield"} <= _labels(graph)
    edges = _edges(graph)
    assert ("Treasury Bond", "hasYield", "Yield", "relation") in edges
    assert ("Treasury Bond", "subClassOf", "Asset", "subclass") in edges
    bond = next(n for n in graph.nodes if n.label == "Treasury Bond")
    details = "\n".join(bond.details)
    assert "A sovereign bond issued by the Treasury." in details
    assert "alt: T-Bond" in details


def test_ontology_graph_does_not_draw_owl_thing_as_a_node():
    ttl = """
    @prefix : <http://olaf.local/ontology#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

    :Root a owl:Class ; rdfs:label "Root" ; rdfs:subClassOf owl:Thing .
    :rel a owl:ObjectProperty ; rdfs:label "rel" ; rdfs:domain :Root ; rdfs:range rdfs:Resource .
    """
    graph = ontology_graph(ttl)
    ids = {n.id for n in graph.nodes} | {e.target for e in graph.edges}
    assert "Root" in _labels(graph)
    assert not any(i.endswith(("owl#Thing", "rdf-schema#Resource")) for i in ids)


def test_ontology_graph_highlights_focus_nodes():
    graph = ontology_graph(_TTL, highlight={"http://olaf.local/ontology#Car"})
    assert [n.label for n in graph.nodes if n.highlighted] == ["Car"]


# ── extract_subgraph: the part of the ontology an answer is about ─────────────

_CHAIN_TTL = """
@prefix : <http://olaf.local/ontology#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Thing2 a owl:Class ; rdfs:label "Far Away" .
:Vehicle a owl:Class ; rdfs:label "Vehicle" ; rdfs:subClassOf :Thing2 .
:Car a owl:Class ; rdfs:label "Car" ; rdfs:subClassOf :Vehicle .
:Engine a owl:Class ; rdfs:label "Engine" .
:Unrelated a owl:Class ; rdfs:label "Unrelated" .

:hasEngine a owl:ObjectProperty ; rdfs:label "hasEngine" ;
    rdfs:domain :Car ; rdfs:range :Engine .

:TeslaModel3 a owl:NamedIndividual , :Car ; rdfs:label "Tesla Model 3" .
:Car <urn:olaf:extractedFrom> <urn:olaf:chunk:chunk-42> .
"""


def _subjects(ttl: str) -> set[str]:
    from rdflib import Graph

    g = Graph()
    g.parse(data=ttl, format="turtle")
    return {str(s).rsplit("#", 1)[-1] for s in g.subjects()}


def test_extract_subgraph_keeps_focus_and_direct_neighbors_only():
    sub, focus = extract_subgraph(_CHAIN_TTL, ["http://olaf.local/ontology#Car"])
    assert focus == {"http://olaf.local/ontology#Car"}
    subjects = _subjects(sub)
    # Car's parent, the individual typed Car, and the class it links through hasEngine.
    assert {"Car", "Vehicle", "TeslaModel3", "Engine", "hasEngine"} <= subjects
    assert "Unrelated" not in subjects
    # Vehicle's own parent is two hops away: neither drawn nor kept as an edge target.
    assert "Thing2" not in subjects
    assert "Far Away" not in sub


def test_extract_subgraph_without_neighbors_keeps_only_focus_nodes():
    sub, _ = extract_subgraph(_CHAIN_TTL, ["http://olaf.local/ontology#Car"], neighbors=False)
    subjects = _subjects(sub)
    assert "Car" in subjects
    assert "Vehicle" not in subjects
    assert "TeslaModel3" not in subjects


def test_extract_subgraph_drops_uris_that_are_not_ontology_entities():
    _, focus = extract_subgraph(_CHAIN_TTL, [
        "http://www.w3.org/2000/01/rdf-schema#label",
        "urn:olaf:chunk:chunk-42",
        "http://elsewhere.org/X",
        "http://olaf.local/ontology#Engine",
    ])
    assert focus == {"http://olaf.local/ontology#Engine"}


def test_extract_subgraph_brings_in_a_focus_property_domain_and_range():
    sub, focus = extract_subgraph(
        _CHAIN_TTL, ["http://olaf.local/ontology#hasEngine"], neighbors=False,
    )
    assert focus == {"http://olaf.local/ontology#hasEngine"}
    assert {"Car", "Engine", "hasEngine"} <= _subjects(sub)


def test_extract_subgraph_keeps_provenance_for_the_tooltip():
    sub, _ = extract_subgraph(_CHAIN_TTL, ["http://olaf.local/ontology#Car"], neighbors=False)
    car = next(n for n in ontology_graph(sub).nodes if n.label == "Car")
    assert any("chunk-42" in line for line in car.details)


def test_extract_subgraph_with_no_focus_is_empty():
    sub, focus = extract_subgraph(_CHAIN_TTL, [])
    assert focus == set()
    assert _subjects(sub) == set()


_INFERRED_TTL = """
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix ex: <http://olaf.local/ontology#> .

ex:Car a owl:Class ; rdfs:label "Car" ; rdfs:subClassOf ex:Vehicle .
ex:Vehicle a owl:Class ; rdfs:label "Vehicle" ; rdfs:subClassOf ex:Artefact .
ex:Artefact a owl:Class ; rdfs:label "Artefact" .
ex:Car rdfs:subClassOf ex:Artefact .
<urn:olaf:stmt:1> a rdf:Statement ; rdf:subject ex:Car ; rdf:predicate rdfs:subClassOf ;
    rdf:object ex:Artefact ; <urn:olaf:inferredBy> "pellet" .
"""


def test_ontology_graph_marks_inferred_edges():
    edges = _edges(ontology_graph(_INFERRED_TTL))
    assert ("Car", "subClassOf", "Artefact", "inferred") in edges
    assert ("Car", "subClassOf", "Vehicle", "subclass") in edges
    assert ("Vehicle", "subClassOf", "Artefact", "subclass") in edges


def test_ontology_graph_can_hide_inferred_edges():
    edges = _edges(ontology_graph(_INFERRED_TTL, show_inferred=False))
    assert not any(kind == "inferred" for *_, kind in edges)
    assert len(edges) == 2


def test_extract_subgraph_keeps_inferred_marks():
    sub, _ = extract_subgraph(_INFERRED_TTL, ["http://olaf.local/ontology#Car"])
    assert any(e.kind == "inferred" for e in ontology_graph(sub).edges)
