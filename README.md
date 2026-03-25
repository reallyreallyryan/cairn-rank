# cairn-rank

Personalized relevance scoring with self-improving feedback loops.

## The Problem

Existing reranking tools handle generic relevance well, but nobody has packaged the full personalized loop: **retrieve → rerank → calibrate from human feedback → evaluate → improve**. cairn-rank does this.

## Install

```bash
pip install cairn-rank
```

For development:

```bash
git clone https://github.com/reallyrealyryan/cairn-rank.git
cd cairn-rank
pip install -e ".[dev]"
```

## Quick Start

```python
from cairn_rank import CrossEncoderReranker, Document

# Create a reranker (downloads ~80MB model on first run)
reranker = CrossEncoderReranker()

# Define documents to rank
docs = [
    Document(content="LangGraph enables building stateful AI agents with memory"),
    Document(content="The best chocolate chip cookie recipe uses brown butter"),
    Document(content="Cross-encoders score query-document pairs for relevance"),
]

# Rank by relevance to a query
ranked = reranker.rank("AI agent memory architecture", docs)

for item in ranked:
    print(f"{item.score:.3f}  {item.document.content[:60]}")
```

## Modules

| Module | Status | Description |
|--------|--------|-------------|
| `reranker` | **Alpha** | Cross-encoder reranking via sentence-transformers |
| `scorer` | Planned | Orchestrator combining multiple scoring signals |
| `feedback` | Planned | Feedback store for human judgments |
| `evaluation` | Planned | Eval pipeline for scoring quality metrics |

## Roadmap

1. **Cross-encoder reranker** (Sprint 8) — Done
2. **Feedback loop + scorer orchestrator** (Sprint 9)
3. **Eval pipeline extraction** (Sprint 10)
4. **Memory eval + dream cycle** (future)

## Status

**Alpha** — API will change. Not yet published to PyPI. Use editable install for now.

## License

MIT
