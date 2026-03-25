"""Shared data types for cairn-rank."""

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
