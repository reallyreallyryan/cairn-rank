"""Cross-encoder reranking for relevance scoring."""

from __future__ import annotations

from sentence_transformers import CrossEncoder

from cairn_rank.types import Document, ScoredDocument


class CrossEncoderReranker:
    """Reranks documents by relevance using a cross-encoder model.

    Cross-encoders process query-document pairs together, achieving
    deeper semantic understanding than embedding similarity alone.

    Args:
        model_name: HuggingFace model identifier. Defaults to a small,
            fast model suitable for CPU/MPS inference.
        device: Torch device string. None = auto-detect (MPS on Apple Silicon).
        batch_size: Batch size for inference.

    Example:
        >>> reranker = CrossEncoderReranker()
        >>> docs = [Document(content="AI agents use memory..."), ...]
        >>> ranked = reranker.rank("agent memory architecture", docs)
        >>> for item in ranked:
        ...     print(f"{item.score:.3f} {item.document.title}")
    """

    # Recommended models (from smallest/fastest to largest/most accurate):
    # - "cross-encoder/ms-marco-MiniLM-L-6-v2"  (~22M params, fastest)
    # - "cross-encoder/ms-marco-MiniLM-L-12-v2"  (~33M params, balanced)
    # - "BAAI/bge-reranker-v2-m3"                (~568M params, multilingual, most accurate)

    DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = CrossEncoder(model_name, device=device)

    def rank(
        self,
        query: str,
        documents: list[Document],
        top_k: int | None = None,
    ) -> list[ScoredDocument]:
        """Rank documents by relevance to query.

        Args:
            query: The search query or interest description.
            documents: Documents to rank.
            top_k: If set, return only the top K results. None = return all.

        Returns:
            List of ScoredDocument sorted by relevance (highest first).
        """
        if not documents:
            return []

        # Build query-document pairs for cross-encoder
        pairs = [(query, doc.content) for doc in documents]

        # Score all pairs
        scores = self._model.predict(pairs, batch_size=self.batch_size)

        # Combine scores with documents
        scored = [
            ScoredDocument(
                document=doc,
                score=float(score),
                score_type="cross-encoder",
                metadata={"model": self.model_name},
            )
            for doc, score in zip(documents, scores)
        ]

        # Sort by score descending
        scored.sort(key=lambda x: x.score, reverse=True)

        if top_k is not None:
            scored = scored[:top_k]

        return scored

    def score_pair(self, query: str, document: Document) -> float:
        """Score a single query-document pair.

        Convenience method for scoring individual items.
        """
        score = self._model.predict([(query, document.content)])
        return float(score[0])
