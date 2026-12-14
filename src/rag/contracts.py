from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


RouteKind = Literal["corpus_rag", "deterministic_slice", "refusal"]


@dataclass(frozen=True)
class SourceChunk:
    """A deterministic text passage loaded from a governed markdown source."""

    chunk_id: str
    source_path: str
    section_heading: str
    text: str
    score: float = 0.0


@dataclass(frozen=True)
class Citation:
    """Source attribution attached to a grounded answer."""

    source_path: str
    section_heading: str
    chunk_id: str
    score: float


@dataclass(frozen=True)
class RagResponse:
    """Standardized output returned by the RAG / governance query layer."""

    question: str
    route: RouteKind
    answer: str
    refused: bool = False
    refusal_reason: str | None = None
    citations: list[Citation] = field(default_factory=list)
    slice_records: list[dict[str, Any]] = field(default_factory=list)
    deterministic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "route": self.route,
            "answer": self.answer,
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "citations": [
                {
                    "source_path": c.source_path,
                    "section_heading": c.section_heading,
                    "chunk_id": c.chunk_id,
                    "score": c.score,
                }
                for c in self.citations
            ],
            "slice_records": self.slice_records,
            "deterministic": self.deterministic,
        }