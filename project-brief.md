# cairn-rank Sprint 8: Library Scaffold + Cross-Encoder Reranker

## Project Brief for Claude Code

**Sprint:** 8
**Estimated sessions:** 2-3
**Depends on:** Sprint 7 (completed 2026-03-24 — cairn digest hardening + eval pipeline)
**Blocks:** Sprint 9 (Feedback Loop Module)

---

## What Is cairn-rank?

cairn-rank is a **new, separate Python library** — not part of the cairn agent codebase. It's a pip-installable package for personalized relevance scoring with self-improving feedback loops.

**The gap it fills:** The industry standard for relevance scoring is two-stage retrieval with reranking (cross-encoder models). But nobody has packaged the full personalized loop: retrieve → rerank → calibrate from human feedback → evaluate → improve. cairn-rank does this.

**Born from cairn:** cairn's digest pipeline already has an embedding pre-filter, LLM relevance scorer, few-shot calibration from approval/rejection history, and an eval pipeline. cairn-rank extracts and improves this into a reusable library. cairn becomes the first consumer. Hearth (a local-first AI memory system) will be the second.

**This sprint:** Set up the package and build the first real module — a cross-encoder reranker. This replaces cairn's current approach of burning a 32B parameter LLM on scoring tasks that a 22M parameter cross-encoder does better and faster.

---

## IMPORTANT: This Is a NEW Repository

Do NOT modify the cairn agent codebase in this sprint. cairn-rank is its own repo, its own package, its own pyproject.toml. The cairn integration happens at the end — cairn will `pip install cairn-rank` and import from it.

**Repository:** Create a new directory/repo for cairn-rank (location TBD — likely ~/Projects/cairn-rank or similar)

---

## Phase 1: Package Scaffold

### Directory Structure

```
cairn-rank/
├── pyproject.toml
├── README.md
├── LICENSE                    # MIT
├── src/
│   └── cairn_rank/
│       ├── __init__.py        # version, top-level imports
│       ├── reranker.py        # Phase 2 — cross-encoder module
│       ├── scorer.py          # Future Sprint 9 — orchestrator
│       ├── feedback.py        # Future Sprint 9 — feedback store
│       ├── evaluation.py      # Future Sprint 10 — eval pipeline
│       └── types.py           # Shared data types
├── tests/
│   ├── __init__.py
│   ├── test_reranker.py       # Phase 2 tests
│   └── conftest.py            # Shared fixtures
└── docs/
    └── README.md              # Future — API docs
```

### pyproject.toml

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "cairn-rank"
version = "0.1.0a1"
description = "Personalized relevance scoring with self-improving feedback loops"
readme = "README.md"
license = {text = "MIT"}
requires-python = ">=3.10"
authors = [
    {name = "Ryan", email = "TBD"}
]
keywords = ["relevance", "ranking", "reranking", "feedback", "evaluation", "ai", "ml"]
classifiers = [
    "Development Status :: 3 - Alpha",
    "Intended Audience :: Developers",
    "License :: OSI Approved :: MIT License",
    "Programming Language :: Python :: 3",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
]

dependencies = [
    "sentence-transformers>=3.0.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-cov>=5.0",
]

[project.urls]
Homepage = "https://github.com/TBD/cairn-rank"
Repository = "https://github.com/TBD/cairn-rank"

[tool.hatch.build.targets.wheel]
packages = ["src/cairn_rank"]
```

### types.py — Shared Data Types

Define core types that all modules will use:

```python
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Document:
    """A document/item to be scored."""
    content: str
    title: str = ""
    url: str = ""
    source: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class ScoredDocument:
    """A document with a relevance score."""
    document: Document
    score: float
    score_type: str = ""  # "cross-encoder", "embedding", "llm", "composite"
    metadata: dict = field(default_factory=dict)


@dataclass
class FeedbackSignal:
    """A human judgment on a scored item."""
    document: Document
    approved: bool
    original_score: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict = field(default_factory=dict)
```

### __init__.py

```python
"""cairn-rank: Personalized relevance scoring with self-improving feedback loops."""

__version__ = "0.1.0a1"

from cairn_rank.types import Document, ScoredDocument, FeedbackSignal
from cairn_rank.reranker import CrossEncoderReranker

__all__ = [
    "Document",
    "ScoredDocument", 
    "FeedbackSignal",
    "CrossEncoderReranker",
]
```

### README.md

Write a clear, concise README covering:
- One-line description: "Personalized relevance scoring with self-improving feedback loops"
- The problem: existing reranking tools handle generic relevance but not personalized scoring with human feedback calibration
- Install: `pip install cairn-rank`
- Quick example showing CrossEncoderReranker usage
- Roadmap: reranker (this sprint) → feedback loop → eval pipeline → memory eval → dream cycle
- Status: alpha, API will change
- License: MIT

---

## Phase 2: Cross-Encoder Reranker Module

### Overview

This is the first real piece of value. A clean wrapper around `sentence-transformers` cross-encoder models that scores query-document pairs for relevance.

**Why this matters:** cairn currently uses Qwen 3 32B (a full LLM) to score article relevance. A cross-encoder (typically 22M-110M parameters) is specifically trained for this task — it's faster, more accurate for relevance scoring, and runs easily on a MacBook M4 Pro.

### Implementation

**File:** `src/cairn_rank/reranker.py`

```python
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
```

### Key Design Decisions

1. **Default to the smallest model.** `ms-marco-MiniLM-L-6-v2` is ~22M params, fast enough for real-time scoring, and runs on CPU/MPS without issues. Users can upgrade to larger models by passing a different `model_name`.

2. **Auto-detect device.** `sentence-transformers` handles MPS (Apple Silicon) detection automatically. No need for us to manage this.

3. **Return ScoredDocument, not raw floats.** The score is attached to the document object so downstream consumers don't need to track index alignment.

4. **Score type metadata.** Every score knows what produced it (`"cross-encoder"`). This matters when cairn combines cross-encoder scores with LLM scores or embedding scores — the eval pipeline needs to know which scorer produced which number.

5. **No normalization.** Cross-encoder scores are logits, not probabilities. Different models have different score ranges. We return raw scores and let the consumer decide how to threshold. This is intentional — normalization should happen at the pipeline level, not inside the reranker.

### Tests

**File:** `tests/test_reranker.py`

```python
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
        # The AI/agent docs should rank above the cookie recipe
        titles = [r.document.title for r in results]
        cookie_idx = titles.index("Cookie Recipe")
        assert cookie_idx == len(results) - 1  # Cookie should be last
    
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
```

**Note:** These tests load real models, so they'll download on first run (~80MB for the default model). They're integration tests, not unit tests. First run will be slow, subsequent runs use cache.

---

## Phase 3: cairn Integration (light touch)

After the library is built and tested, integrate it into cairn's digest pipeline as a proof of concept. This is a SMALL change in cairn — just to validate the library works in a real consumer.

### What Changes in cairn

**File:** cairn's `agent/digest.py` (or a new integration file)

Add cairn-rank as a dependency to cairn's own pyproject.toml:
```toml
dependencies = [
    # ... existing deps
    "cairn-rank>=0.1.0a1",
]
```

Then add a reranking step between the embedding pre-filter and the LLM relevance scorer:

```python
from cairn_rank import CrossEncoderReranker, Document

# After embedding pre-filter, before LLM scoring:
reranker = CrossEncoderReranker()

# Convert digest items to cairn-rank Documents
docs = [
    Document(
        content=f"{item.title}. {item.summary}",
        title=item.title,
        url=item.url,
        source=item.source_name,
    )
    for item in filtered_items
]

# Build the query from active projects and interests
query = "AI agents, agent memory architecture, evaluation pipelines, personal productivity tools"

# Rerank
ranked = reranker.rank(query, docs)

# Use cross-encoder scores alongside or instead of LLM scoring
```

### Important: Don't Break the Existing Pipeline

The cross-encoder reranker is ADDITIVE for now. The existing LLM scoring still runs. This sprint just adds the cross-encoder score alongside it so we can compare in the eval report. In a future sprint, we may replace the LLM scorer entirely — but not yet. We need data first.

The eval report (from Sprint 7) should be updated to include cross-encoder score buckets alongside the existing relevance and embedding score buckets.

---

## Execution Order

### Session 1: Library Scaffold
1. Create the repository/directory
2. Set up pyproject.toml with hatchling build system
3. Create types.py with Document, ScoredDocument, FeedbackSignal
4. Create empty module files (scorer.py, feedback.py, evaluation.py)
5. Create __init__.py with version and exports
6. Write README.md
7. Verify: `pip install -e .` works in a venv
8. **If time:** Start Phase 2

### Session 2: Cross-Encoder Module
1. Implement CrossEncoderReranker in reranker.py
2. Write tests in test_reranker.py
3. Run tests: `pytest tests/test_reranker.py -v`
4. Verify model downloads and runs on M4 Pro (CPU and/or MPS)
5. **If time:** Start Phase 3

### Session 3: cairn Integration
1. Add cairn-rank dependency to cairn's pyproject.toml
2. Add reranking step to cairn's digest pipeline
3. Run digest pipeline end-to-end
4. Generate eval report — compare cross-encoder scores vs existing LLM scores
5. Commit both repos

---

## Verification Checklist

### Library
- [ ] `pip install -e .` works from the cairn-rank directory
- [ ] `from cairn_rank import CrossEncoderReranker, Document` works
- [ ] `pytest tests/ -v` — all tests pass
- [ ] Cross-encoder model downloads and scores documents on M4 Pro
- [ ] Relevant documents score higher than irrelevant ones (basic sanity)
- [ ] README.md has install instructions and usage example

### cairn Integration
- [ ] cairn's digest pipeline runs with cross-encoder reranking step
- [ ] Eval report includes cross-encoder score data
- [ ] Existing LLM scoring still works (not replaced, just augmented)
- [ ] No regressions in digest pipeline behavior

---

## What NOT to Do This Sprint

- **Don't publish to PyPI yet.** We'll do that once the API has settled after Sprint 9. For now, `pip install -e .` (editable local install) is sufficient.
- **Don't build the Scorer orchestrator.** That's Sprint 9.
- **Don't extract the eval pipeline.** That's Sprint 10.
- **Don't normalize cross-encoder scores.** Raw logits for now — normalization decisions come later with more data.
- **Don't replace the LLM scorer in cairn.** Just add the cross-encoder alongside it so we can compare.

---

## Context: How cairn's Digest Pipeline Currently Works

For reference — this is what you're integrating into:

1. **Fetch sources** — RSS/web from digest_sources.yaml
2. **LLM extraction** — Qwen 3 32B via Ollama extracts items (title, summary, URL, source)
3. **Embed items** — Generate embeddings for extracted items
4. **Embedding pre-filter** — Cosine similarity against SCMS memories (pgvector). Threshold: 0.30 (should be lowered to 0.10 per eval report)
5. **LLM relevance scoring** — `summarize_and_score()` in agent/digest.py. Qwen 3 32B scores 0.0-1.0 with few-shot calibration from approval/rejection history. Threshold: 0.60
6. **Queue for review** — Items above threshold go to task_queue (project="_digest_review")
7. **Human review** — Approve (status=completed) or reject (status=cancelled)
8. **Feedback loop** — Approved items become SCMS memories, strengthening future embedding pre-filter

**The cross-encoder slots between steps 4 and 5.** After embedding pre-filter but before LLM scoring. It provides a much more accurate relevance signal than the embedding filter, potentially allowing us to skip the expensive LLM scoring step entirely in a future sprint.

Current eval data (48 items, 2026-03-21 to 2026-03-25):
- Overall approval rate: 81.2%
- 0.6-0.7 relevance: 20% approval (noise)
- 0.9+ relevance: 95% approval (signal)
- Embedding pre-filter too aggressive at 0.30 threshold
- arXiv cs.AI best source (92.9% approval)

---

## What This Enables

After this sprint, cairn-rank exists as a real package with a real module that does something useful. The cross-encoder gives cairn's digest pipeline a scoring layer that's both faster and more accurate than prompting a 32B LLM. And we have comparative data (cross-encoder vs LLM scores vs human judgment) to drive the next sprint's decisions.

Sprint 9 adds the feedback loop and scorer orchestrator — at which point cairn-rank becomes a complete relevance scoring pipeline, not just a reranker wrapper.