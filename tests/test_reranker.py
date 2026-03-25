"""Tests for cross-encoder reranker."""

import pytest
from cairn_rank import CrossEncoderReranker, Document, ScoredDocument


class TestCrossEncoderReranker:
    """Test the reranker module."""

    @pytest.fixture
    def reranker(self):
        """Create a reranker instance. Uses the real model — these are integration tests."""
        return CrossEncoderReranker()

    @pytest.fixture
    def sample_docs(self):
        return [
            Document(
                content="LangGraph enables building stateful AI agents with memory and tool use",
                title="LangGraph Agent Framework",
                source="arXiv",
            ),
            Document(
                content="The best chocolate chip cookie recipe uses brown butter and sea salt",
                title="Cookie Recipe",
                source="Food Blog",
            ),
            Document(
                content="Cross-encoder models score query-document pairs for semantic relevance",
                title="Cross-Encoder Reranking",
                source="HuggingFace Blog",
            ),
        ]

    def test_rank_returns_scored_documents(self, reranker, sample_docs):
        results = reranker.rank("AI agent memory architecture", sample_docs)
        assert len(results) == 3
        assert all(isinstance(r, ScoredDocument) for r in results)

    def test_rank_sorted_by_relevance(self, reranker, sample_docs):
        results = reranker.rank("AI agent memory architecture", sample_docs)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_relevant_doc_ranked_higher(self, reranker, sample_docs):
        results = reranker.rank("AI agent memory architecture", sample_docs)
        # The clearly relevant AI agent doc should rank first
        assert results[0].document.title == "LangGraph Agent Framework"
        # The cookie recipe should score much lower than the top result
        scores_by_title = {r.document.title: r.score for r in results}
        assert scores_by_title["LangGraph Agent Framework"] > scores_by_title["Cookie Recipe"]

    def test_top_k_limits_results(self, reranker, sample_docs):
        results = reranker.rank("AI agent memory", sample_docs, top_k=2)
        assert len(results) == 2

    def test_empty_documents(self, reranker):
        results = reranker.rank("any query", [])
        assert results == []

    def test_score_pair(self, reranker, sample_docs):
        score = reranker.score_pair("AI agents", sample_docs[0])
        assert isinstance(score, float)

    def test_score_type_metadata(self, reranker, sample_docs):
        results = reranker.rank("query", sample_docs)
        assert all(r.score_type == "cross-encoder" for r in results)
        assert all(r.metadata["model"] == reranker.model_name for r in results)

    def test_custom_model(self):
        """Verify a different model can be loaded."""
        reranker = CrossEncoderReranker(
            model_name="cross-encoder/ms-marco-MiniLM-L-12-v2"
        )
        doc = Document(content="test content")
        score = reranker.score_pair("test query", doc)
        assert isinstance(score, float)
