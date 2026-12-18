from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from cogmaps.graph.explorer import ExplorerArtifacts
from cogmaps.rag.pipeline import generate_answer, retrieve_context


def answer_question(*, store, embedder, nlp, llm_client, collection, prompt, num_similar, num_graph):
    """What the Ask page does: retrieve the context, then answer from it."""
    retrieved = retrieve_context(store, embedder, nlp, collection, prompt, num_similar, num_graph)
    return SimpleNamespace(answer=generate_answer(llm_client, prompt, retrieved), retrieved=retrieved)


def test_answer_question_with_eigenmind_labels():
    store = MagicMock()
    embedder = MagicMock()
    embedder.encode_query.return_value = np.zeros(128)
    llm_client = MagicMock()
    llm_client.chat.return_value = "This is an answer [Chunk 1] [Chunk 2]."

    # Similarity search returns Chunk 1
    store.similarity_search.return_value = [
        {"text": "Text 1", "filename": "doc1.pdf", "chunk_id": 0}
    ]

    # Graph explorer returns Chunk 1 (overlapping) and Chunk 2 (distinct)
    fake_artifacts = ExplorerArtifacts(
        graph_html="",
        eigenvalue_png="",
        summary_text="Summary",
        methods_html="",
        excel_path="",
        ranked_chunks=[
            {
                "text": "Text 1",
                "filename": "doc1.pdf",
                "chunk_id": 0,
                "methods": ["spectral_attention"],
                "score": 1,
            },
            {
                "text": "Text 2",
                "filename": "doc2.pdf",
                "chunk_id": 1,
                "methods": ["semantic_bridge", "supported_diversity"],
                "score": 2,
            },
        ],
    )

    with patch("cogmaps.rag.pipeline.GraphExplorer") as mock_explorer_cls:
        mock_explorer = MagicMock()
        mock_explorer.explore.return_value = fake_artifacts
        mock_explorer_cls.return_value = mock_explorer

        result = answer_question(
            store=store,
            embedder=embedder,
            nlp=MagicMock(),
            llm_client=llm_client,
            collection="test_col",
            prompt="What is test?",
            num_similar=2,
            num_graph=2,
        )

    assert result.answer == "This is an answer [Chunk 1] [Chunk 2]."
    assert len(result.retrieved) == 2

    # Chunk 1 was in similarity search and graph exploration
    c1 = result.retrieved[0]
    assert c1["methods"] == ["spectral_attention"]
    assert "Similarity Search + Graph (spectral_attention)" in c1["source_type"]

    # Chunk 2 was in graph exploration only
    c2 = result.retrieved[1]
    assert c2["methods"] == ["semantic_bridge", "supported_diversity"]
    assert c2["source_type"] == "Graph (semantic_bridge, supported_diversity)"



def test_overlapping_graph_chunks_do_not_use_up_num_graph():
    # The top graph chunk is already a similarity hit: it is only relabelled,
    # so num_graph=1 must still bring in one *new* chunk.
    store = MagicMock()
    store.similarity_search.return_value = [{"text": "Text 1", "filename": "a.pdf", "chunk_id": 0}]
    embedder = MagicMock()
    embedder.encode_query.return_value = np.zeros(128)
    llm_client = MagicMock()
    llm_client.chat.return_value = "answer"
    artifacts = ExplorerArtifacts(
        graph_html="", eigenvalue_png="", summary_text="", methods_html="", excel_path="",
        ranked_chunks=[
            {"text": "Text 1", "filename": "a.pdf", "chunk_id": 0, "methods": ["spectral_attention"]},
            {"text": "Text 2", "filename": "b.pdf", "chunk_id": 1, "methods": ["semantic_bridge"]},
        ],
    )

    with patch("cogmaps.rag.pipeline.GraphExplorer") as mock_explorer_cls:
        mock_explorer_cls.return_value.explore.return_value = artifacts
        result = answer_question(
            store=store, embedder=embedder, nlp=MagicMock(), llm_client=llm_client,
            collection="c", prompt="q", num_similar=1, num_graph=1,
        )

    assert [c["text"] for c in result.retrieved] == ["Text 1", "Text 2"]
    assert result.retrieved[0]["methods"] == ["spectral_attention"]


def test_similarity_chunks_are_relabelled_even_with_num_graph_zero():
    store = MagicMock()
    store.similarity_search.return_value = [{"text": "Text 1", "filename": "a.pdf", "chunk_id": 0}]
    embedder = MagicMock()
    embedder.encode_query.return_value = np.zeros(128)
    llm_client = MagicMock()
    llm_client.chat.return_value = "answer"
    artifacts = ExplorerArtifacts(
        graph_html="", eigenvalue_png="", summary_text="", methods_html="", excel_path="",
        ranked_chunks=[
            {"text": "Text 2", "filename": "b.pdf", "chunk_id": 1, "methods": ["semantic_bridge"]},
            {"text": "Text 1", "filename": "a.pdf", "chunk_id": 0, "methods": ["spectral_attention"]},
        ],
    )

    with patch("cogmaps.rag.pipeline.GraphExplorer") as mock_explorer_cls:
        mock_explorer_cls.return_value.explore.return_value = artifacts
        result = answer_question(
            store=store, embedder=embedder, nlp=MagicMock(), llm_client=llm_client,
            collection="c", prompt="q", num_similar=1, num_graph=0,
        )

    assert [c["text"] for c in result.retrieved] == ["Text 1"]
    assert result.retrieved[0]["methods"] == ["spectral_attention"]
