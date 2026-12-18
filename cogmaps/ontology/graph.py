"""Renders an exported OLAF Turtle ontology as a navigable pyvis graph.

Styling mirrors :mod:`cogmaps.graph.explorer` (same background/text/edge
colors, a frozen-after-stabilization physics setup) so the ontology graph
tab reads as part of the same app rather than a foreign embed.
"""
from __future__ import annotations

import html
import json
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field

from pyvis.network import Network
from rdflib import OWL, RDF, RDFS, SKOS, BNode, Graph, Literal, URIRef

from cogmaps.config import (
    GRAPH_BG_COLOR,
    GRAPH_EDGE_COLOR,
    GRAPH_TEXT_COLOR,
    METHOD_COLORS,
    PROMPT_NODE_COLOR,
)

CLASS_COLOR = METHOD_COLORS["supported_diversity"]
INDIVIDUAL_COLOR = METHOD_COLORS["semantic_bridge"]
# Border of the nodes an Ontology Explorer answer is built on — same accent as
# the prompt node on the Graph Explorer page.
HIGHLIGHT_COLOR = PROMPT_NODE_COLOR

# OLAF's provenance predicate — see olaf.ontology.concept_create/individual_create,
# which (when given source_chunk_id) insert <uri> <urn:olaf:extractedFrom>
# <urn:olaf:chunk:{id}>. Not currently populated for properties/relations, and not
# added again when concept_create/individual_create is called on an already-existing
# URI (dedup/reuse) — only whatever this triple already holds is surfaced here.
_EXTRACTED_FROM = URIRef("urn:olaf:extractedFrom")
_CHUNK_URI_PREFIX = "urn:olaf:chunk:"
# Marks, on a triple's rdf:Statement node, a triple materialized by OLAF's reasoner
# (ontology_infer) — olaf.ontology.INFERRED_BY. Such a triple has no source chunk.
_INFERRED_BY = URIRef("urn:olaf:inferredBy")
INFERRED_EDGE_STYLE = {"dashes": [2, 6], "width": 1, "color": {"opacity": 0.45}}
# Vocabulary terms (owl:Thing, rdfs:Resource…) are never drawn as nodes.
_BUILTIN_NAMESPACES = (str(OWL), str(RDF), str(RDFS))


def _is_domain_class(node) -> bool:
    return isinstance(node, URIRef) and not str(node).startswith(_BUILTIN_NAMESPACES)


def _chunk_id_from_uri(uri: URIRef) -> str:
    s = str(uri)
    return s[len(_CHUNK_URI_PREFIX):] if s.startswith(_CHUNK_URI_PREFIX) else s

def _physics_options(show_physics_controls: bool) -> dict:
    return {
        "physics": {
            "solver": "barnesHut",
            "barnesHut": {
                "gravitationalConstant": -8000, "centralGravity": 0.25,
                "springLength": 140, "springConstant": 0.04,
                "damping": 0.1, "avoidOverlap": 0.5,
            },
            "stabilization": {"iterations": 1000, "fit": True},
        },
        "edges": {"color": {"color": GRAPH_EDGE_COLOR, "highlight": GRAPH_EDGE_COLOR}, "arrows": "to"},
        "configure": {"enabled": show_physics_controls, "filter": "physics", "showButton": True},
    }


def _remove_blank_card_chrome(path: str) -> None:
    """Strip pyvis's leftover Bootstrap ``.card`` chrome around the graph.

    pyvis's template wraps ``#mynetwork`` in a Bootstrap ``.card`` div and
    leaves empty ``<center><h1></h1></center>`` placeholders for an unset
    title. ``#mynetwork`` itself gets our cream background, but the card and
    the page body don't — any leftover margin/padding around it (card
    padding, empty heading margins, or the embedding iframe simply being
    taller than the rendered content) shows through as a plain white
    rectangle. Matching the body/card background closes that gap instead of
    trying to pixel-match every box model involved.
    """
    style = (
        f"<style>html,body{{margin:0;padding:0;background:{GRAPH_BG_COLOR};}}"
        f".card{{background:{GRAPH_BG_COLOR} !important;border:none !important;}}</style>\n"
    )
    with open(path, encoding="utf-8") as f:
        content = f.read()
    content = content.replace("</head>", style + "</head>", 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _freeze_physics_after_stabilization(path: str) -> None:
    """Turn physics off once the layout settles — see cogmaps.graph.explorer for why."""
    snippet = (
        '<script>\n'
        'if (typeof network !== "undefined") {\n'
        '  network.once("stabilizationIterationsDone", function () {\n'
        '    network.setOptions({ physics: false });\n'
        '  });\n'
        '}\n'
        '</script>\n'
    )
    with open(path, encoding="utf-8") as f:
        content = f.read()
    content = content.replace("</body>", snippet + "</body>", 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _add_search_box(path: str) -> None:
    """Overlay a search field on the graph that zooms onto a concept or a relation.

    Suggestions list every node label and every relation (edge label, without the
    "(inferred)" suffix). Enter on a node name selects it and centers on it — Enter
    again cycles through the other partial matches; on a relation name, every edge
    carrying it is selected and the view fits their endpoints. Escape clears.
    """
    snippet = f"""<style>
#cogmaps-search {{position:absolute;top:10px;left:10px;z-index:10;display:flex;gap:6px;
  align-items:center;font-family:sans-serif;font-size:13px;}}
#cogmaps-search input {{width:240px;padding:5px 8px;border:1px solid {GRAPH_EDGE_COLOR};
  border-radius:6px;background:{GRAPH_BG_COLOR};color:{GRAPH_TEXT_COLOR};outline:none;}}
#cogmaps-search span {{color:{GRAPH_TEXT_COLOR};opacity:0.7;}}
</style>
<div id="cogmaps-search">
  <input list="cogmaps-search-options" placeholder="Search a concept or relation…" autocomplete="off">
  <datalist id="cogmaps-search-options"></datalist>
  <span></span>
</div>
<script>
(function () {{
  if (typeof network === "undefined") return;
  var box = document.getElementById("cogmaps-search");
  var input = box.querySelector("input"), status = box.querySelector("span");
  var relationOf = function (e) {{ return (e.label || "").replace(/ \\(inferred\\)$/, ""); }};
  var norm = function (s) {{ return (s || "").trim().toLowerCase(); }};

  var options = document.getElementById("cogmaps-search-options");
  var seen = {{}};
  nodes.get().map(function (n) {{ return n.label; }})
    .concat(edges.get().map(relationOf))
    .forEach(function (label) {{
      if (!label || seen[label]) return;
      seen[label] = true;
      var opt = document.createElement("option");
      opt.value = label;
      options.appendChild(opt);
    }});

  var lastQuery = null, matchIndex = 0;
  var anim = {{ duration: 600, easingFunction: "easeInOutQuad" }};
  // vis-network's animated moves can end off target, so each one is followed by the
  // same move without animation, which lands exactly.
  var snap = null;
  function animate(move, view) {{
    clearTimeout(snap);
    move(Object.assign({{ animation: anim }}, view));
    snap = setTimeout(function () {{ move(view); }}, anim.duration + 50);
  }}
  var moveTo = network.moveTo.bind(network), fit = network.fit.bind(network);

  function search() {{
    var q = norm(input.value);
    if (!q) return;
    matchIndex = q === lastQuery ? matchIndex + 1 : 0;
    lastQuery = q;

    var exactNodes = nodes.get({{ filter: function (n) {{ return norm(n.label) === q; }} }});
    var relEdges = edges.get({{ filter: function (e) {{ return norm(relationOf(e)) === q; }} }});
    if (!exactNodes.length && relEdges.length) {{
      var ends = {{}};
      relEdges.forEach(function (e) {{ ends[e.from] = true; ends[e.to] = true; }});
      network.setSelection({{ nodes: [], edges: relEdges.map(function (e) {{ return e.id; }}) }});
      animate(fit, {{ nodes: Object.keys(ends) }});
      status.textContent = relEdges.length + " relation(s)";
      return;
    }}
    var matches = exactNodes.length ? exactNodes
      : nodes.get({{ filter: function (n) {{ return norm(n.label).indexOf(q) !== -1; }} }});
    if (!matches.length) {{ status.textContent = "no match"; return; }}
    var node = matches[matchIndex % matches.length];
    network.selectNodes([node.id]);
    animate(moveTo, {{ position: network.getPositions([node.id])[node.id], scale: 1.5 }});
    status.textContent = matches.length > 1
      ? (matchIndex % matches.length + 1) + "/" + matches.length + " — Enter for next" : "";
  }}

  input.addEventListener("keydown", function (ev) {{
    if (ev.key === "Enter") {{ ev.preventDefault(); search(); }}
    if (ev.key === "Escape") {{
      input.value = ""; status.textContent = ""; lastQuery = null;
      network.unselectAll();
      animate(fit, {{}});
    }}
  }});
  // Picking a suggestion from the list searches right away.
  input.addEventListener("input", function (ev) {{
    if (!ev.inputType || ev.inputType === "insertReplacementText") search();
  }});
}})();
</script>
"""
    with open(path, encoding="utf-8") as f:
        content = f.read()
    content = content.replace("</body>", snippet + "</body>", 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _local_name(uri: URIRef) -> str:
    s = str(uri)
    return s.rsplit("#", 1)[-1].rsplit("/", 1)[-1]


def _label(g: Graph, node: URIRef) -> str:
    label = g.value(node, RDFS.label)
    return str(label) if label else _local_name(node)


def _classify(g: Graph) -> tuple[set, set, set, set]:
    """``(classes, individuals, object_properties, datatype_properties)`` of ``g``.

    Classes also include external or seed classes that are only referenced
    through ``rdfs:subClassOf`` or an object property's domain/range.
    """
    classes = set(g.subjects(RDF.type, OWL.Class))
    individuals = set(g.subjects(RDF.type, OWL.NamedIndividual))
    object_properties = set(g.subjects(RDF.type, OWL.ObjectProperty))
    datatype_properties = set(g.subjects(RDF.type, OWL.DatatypeProperty))

    # Include external or seed classes referenced in subClassOf
    for s, o in g.subject_objects(RDFS.subClassOf):
        if _is_domain_class(s):
            classes.add(s)
        if _is_domain_class(o):
            classes.add(o)

    # Include classes referenced in domain/range of object properties
    for prop in object_properties:
        d = g.value(prop, RDFS.domain)
        r = g.value(prop, RDFS.range)
        if _is_domain_class(d):
            classes.add(d)
        if _is_domain_class(r):
            classes.add(r)

    return classes, individuals, object_properties, datatype_properties


def extract_subgraph(ttl: str, uris: Iterable[str], *, neighbors: bool = True) -> tuple[str, set[str]]:
    """Cut the part of an ontology that ``uris`` are about out of its Turtle.

    Returns ``(subgraph_turtle, focus)``: ``focus`` is the subset of ``uris``
    that are classes, individuals or properties of the ontology (anything else
    — vocabulary terms, chunk URIs, URIs from another graph — is dropped).
    The subgraph keeps the focus classes and individuals, the classes a focus
    property links (its domain and range) and, with ``neighbors``, every class
    or individual directly connected to a focus node. Only triples between
    kept nodes survive (plus their labels, comments, types and provenance),
    so :func:`build_pyvis_html` draws no node beyond them.
    """
    g = Graph()
    g.parse(data=ttl, format="turtle")
    classes, individuals, object_properties, datatype_properties = _classify(g)
    nodes = classes | individuals
    properties = object_properties | datatype_properties

    focus = {URIRef(u) for u in uris} & (nodes | properties)
    keep = focus & nodes
    for prop in focus & properties:
        keep.update(n for n in (g.value(prop, RDFS.domain), g.value(prop, RDFS.range)) if n in nodes)
    if neighbors:
        for n in focus & nodes:
            keep.update(o for o in g.objects(n) if o in nodes)
            keep.update(s for s in g.subjects(object=n) if s in nodes)
            # Schema relations: the class at the other end of a property n is the domain or range of.
            for prop in object_properties:
                ends = (g.value(prop, RDFS.domain), g.value(prop, RDFS.range))
                if n in ends:
                    keep.update(e for e in ends if e in nodes)

    def keeps(s, p, o) -> bool:
        return isinstance(o, Literal) or o in keep or p in (RDF.type, _EXTRACTED_FROM)

    sub = Graph()
    for prefix, ns in g.namespaces():
        sub.bind(prefix, ns)
    used_properties = set(focus & properties)
    for s, p, o in g:
        if s in keep and keeps(s, p, o):
            sub.add((s, p, o))
            if p in properties:
                used_properties.add(p)
    # Declarations of the properties drawn as edges — instance assertions above,
    # or a schema domain -> range edge between two kept classes.
    for prop in properties:
        if prop in used_properties or (g.value(prop, RDFS.domain) in keep and g.value(prop, RDFS.range) in keep):
            for p, o in g.predicate_objects(prop):
                if keeps(prop, p, o):
                    sub.add((prop, p, o))
    # Statement nodes of the triples between kept nodes, so that build_pyvis_html can
    # still tell inferred triples (urn:olaf:inferredBy) from extracted ones.
    for st in g.subjects(RDF.type, RDF.Statement):
        if g.value(st, RDF.subject) in keep and g.value(st, RDF.object) in keep:
            for p, o in g.predicate_objects(st):
                sub.add((st, p, o))
    return sub.serialize(format="turtle"), {str(u) for u in focus}


def inferred_triples(g: Graph) -> set[tuple[URIRef, URIRef, URIRef]]:
    """Triples that are only there because the reasoner inferred them: described by a
    statement node marked ``urn:olaf:inferredBy``, and by none carrying a source chunk."""
    def described(statements) -> set:
        return {
            (g.value(st, RDF.subject), g.value(st, RDF.predicate), g.value(st, RDF.object))
            for st in statements
        }
    marked = described(g.subjects(_INFERRED_BY, None))
    extracted = described(st for st in g.subjects(_EXTRACTED_FROM, None) if (st, RDF.type, RDF.Statement) in g)
    return marked - extracted


@dataclass
class OntologyNode:
    id: str
    label: str
    # "class" or "individual".
    kind: str
    # Comment, definition, alternative labels, attribute values and source chunks, one per line.
    details: list[str]
    highlighted: bool


@dataclass
class OntologyEdge:
    source: str
    target: str
    label: str
    # "subclass" (rdfs:subClassOf), "relation" (an object property) or "inferred" (by the reasoner).
    kind: str


@dataclass
class OntologyGraph:
    nodes: list[OntologyNode] = field(default_factory=list)
    edges: list[OntologyEdge] = field(default_factory=list)


def ontology_graph(
    ttl: str, *, highlight: Collection[str] = (), show_inferred: bool = True,
) -> OntologyGraph:
    """The classes and individuals of ``ttl``, and the edges between them, to draw.

    Nodes: ``owl:Class`` and ``owl:NamedIndividual`` subjects, labeled via
    ``rdfs:label`` (falling back to the URI's local name). Edges:
    ``rdfs:subClassOf`` (hierarchy) and any user-declared ``owl:ObjectProperty``
    relation between two such nodes, as an assertion or as its schema's domain
    -> range. Datatype property values, comments, and any
    ``urn:olaf:extractedFrom`` source-chunk link(s) are folded into the node's
    details instead of becoming separate nodes.

    Nodes whose URI is in ``highlight`` are marked ``highlighted``. Edges
    materialized by the reasoner (see :func:`inferred_triples`) are of kind
    ``inferred`` — or left out when ``show_inferred`` is False.
    """
    g = Graph()
    g.parse(data=ttl, format="turtle")
    classes, individuals, object_properties, datatype_properties = _classify(g)
    nodes = classes | individuals

    graph = OntologyGraph()
    for n in nodes:
        details = []
        comment = g.value(n, RDFS.comment)
        if comment:
            details.append(str(comment))
        definition = g.value(n, SKOS.definition)
        if definition:
            details.append(str(definition))
        alt_labels = list(g.objects(n, SKOS.altLabel))
        if alt_labels:
            details.append(f"alt: {', '.join(str(alt) for alt in alt_labels)}")
        for p, o in g.predicate_objects(n):
            if p in datatype_properties:
                details.append(f"{_label(g, p)}: {o}")
        source_chunks = [_chunk_id_from_uri(o) for o in g.objects(n, _EXTRACTED_FROM)]
        if source_chunks:
            details.append(f"source chunk(s): {', '.join(source_chunks)}")
        graph.nodes.append(OntologyNode(
            id=str(n), label=_label(g, n), kind="class" if n in classes else "individual",
            details=details, highlighted=str(n) in highlight,
        ))

    edges_added: set[tuple[str, str, str]] = set()
    inferred = inferred_triples(g)

    def add_edge(s, p, o, label: str) -> None:
        key = (str(s), str(o), label)
        if key in edges_added:
            return
        if (s, p, o) in inferred:
            if show_inferred:
                graph.edges.append(OntologyEdge(str(s), str(o), label, "inferred"))
        else:
            graph.edges.append(OntologyEdge(str(s), str(o), label,
                                            "subclass" if p == RDFS.subClassOf else "relation"))
        edges_added.add(key)

    for s, o in g.subject_objects(RDFS.subClassOf):
        if s in nodes and isinstance(o, URIRef) and o in nodes:
            add_edge(s, RDFS.subClassOf, o, "subClassOf")

    for prop in object_properties:
        prop_label = _label(g, prop)
        # 1. Instance assertions (s prop o)
        for s, o in g.subject_objects(prop):
            if isinstance(o, BNode) or s not in nodes or o not in nodes:
                continue
            add_edge(s, prop, o, prop_label)
        # 2. Schema domain -> range relations
        domain = g.value(prop, RDFS.domain)
        range_ = g.value(prop, RDFS.range)
        if (
            isinstance(domain, URIRef) and isinstance(range_, URIRef)
            and domain in nodes and range_ in nodes
        ):
            key = (str(domain), str(range_), prop_label)
            if key not in edges_added:
                graph.edges.append(OntologyEdge(str(domain), str(range_), prop_label, "relation"))
                edges_added.add(key)
    return graph


def build_pyvis_html(
    ttl: str,
    output_path: str,
    *,
    show_physics_controls: bool = True,
    highlight: Collection[str] = (),
    show_inferred: bool = True,
) -> str:
    """Parse ``ttl`` and render a navigable pyvis graph of :func:`ontology_graph` to ``output_path``.

    ``show_physics_controls`` toggles vis-network's built-in physics-tuning
    panel (sliders for gravity/spring length/etc.) below the graph — on by
    default, off for the Ontology Explorer page.

    Highlighted nodes get a thick :data:`HIGHLIGHT_COLOR` border and a larger
    size. Subclass edges are dashed; inferred ones dotted and faded, labeled
    "(inferred)".
    """
    graph = ontology_graph(ttl, highlight=highlight, show_inferred=show_inferred)
    net = Network(height="800px", width="100%", notebook=False, directed=True,
                  bgcolor=GRAPH_BG_COLOR, font_color=GRAPH_TEXT_COLOR)

    for node in graph.nodes:
        color = CLASS_COLOR if node.kind == "class" else INDIVIDUAL_COLOR
        title = html.escape("\n".join(node.details) or node.label)
        style = (
            {"color": {"background": color, "border": HIGHLIGHT_COLOR}, "borderWidth": 4, "size": 18}
            if node.highlighted else {"color": color}
        )
        net.add_node(node.id, label=node.label, title=title,
                     shape="ellipse" if node.kind == "class" else "dot", **style)

    for edge in graph.edges:
        if edge.kind == "inferred":
            net.add_edge(edge.source, edge.target, label=f"{edge.label} (inferred)", **INFERRED_EDGE_STYLE)
        elif edge.kind == "subclass":
            net.add_edge(edge.source, edge.target, label=edge.label, dashes=True)
        else:
            net.add_edge(edge.source, edge.target, label=edge.label)

    net.set_options(json.dumps(_physics_options(show_physics_controls)))
    net.save_graph(output_path)
    _freeze_physics_after_stabilization(output_path)
    _add_search_box(output_path)
    _remove_blank_card_chrome(output_path)
    return output_path
