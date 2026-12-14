from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from src.rag.contracts import RagResponse, SourceChunk
from src.rag.retriever import answer_from_corpus

DEFAULT_SLICES_PATH = Path("docs/lapse_model_slices.jsonl")

_SLICE_KEYWORDS = {
    "a/e",
    "ae",
    "actual",
    "expected",
    "slice",
    "slices",
    "exposure",
    "delta",
    "deltas",
    "credibility",
    "low_credibility_watch",
    "watch",
    "jsonl",
}


def is_slice_query(question: str) -> bool:
    """Detect queries targeting structured numerical slice records."""
    lowered = question.lower()
    if any(kw in lowered for kw in ("a/e", "low_credibility_watch", ".jsonl")):
        return True
    tokens = set(re.findall(r"[a-z0-9_]+", lowered))
    return bool(tokens & _SLICE_KEYWORDS)


def load_slice_records(slices_path: Path = DEFAULT_SLICES_PATH) -> list[dict[str, Any]]:
    """Load JSONL slice records deterministically."""
    if not slices_path.exists():
        raise FileNotFoundError(f"Slice file not found: {slices_path}")

    records: list[dict[str, Any]] = []
    with slices_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object at {slices_path}:{line_num}")
            records.append(item)

    records.sort(key=lambda r: str(r.get("slice_id", r.get("id", ""))))
    return records


def query_slice_records(
    question: str,
    records: Iterable[dict[str, Any]] | None = None,
    slices_path: Path = DEFAULT_SLICES_PATH,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Filter slice records deterministically by watch flag, slice ID, or field tokens."""
    all_records = list(records) if records is not None else load_slice_records(slices_path)
    lowered = question.lower()
    tokens = set(re.findall(r"[a-z0-9_]+", lowered))

    if "low_credibility_watch" in lowered or ("low" in tokens and "credibility" in tokens):
        matched = [r for r in all_records if bool(r.get("low_credibility_watch")) is True]
        return matched[:limit]

    matched = []
    for rec in all_records:
        haystack = json.dumps(rec, sort_keys=True).lower()
        rec_tokens = set(re.findall(r"[a-z0-9_]+", haystack))
        if tokens & rec_tokens:
            matched.append(rec)

    return matched[:limit]


def route_question(
    question: str,
    chunks: Iterable[SourceChunk] | None = None,
    records: Iterable[dict[str, Any]] | None = None,
    slices_path: Path = DEFAULT_SLICES_PATH,
    top_k: int = 3,
    min_score: float = 0.15,
) -> RagResponse:
    """Route a question to deterministic slice lookup, corpus RAG, or an explicit refusal."""
    cleaned = question.strip()
    if not cleaned:
        return RagResponse(
            question=question,
            route="refusal",
            answer="Refused: no question was provided.",
            refused=True,
            refusal_reason="Empty query.",
            citations=[],
            slice_records=[],
        )

    if is_slice_query(cleaned):
        matched_records = query_slice_records(
            question=cleaned,
            records=records,
            slices_path=slices_path,
        )
        if not matched_records:
            return RagResponse(
                question=cleaned,
                route="refusal",
                answer=(
                    f"Refused: no matching records found in {slices_path.as_posix()} "
                    f"for '{cleaned}'."
                ),
                refused=True,
                refusal_reason="Zero deterministic slice records matched query.",
                citations=[],
                slice_records=[],
            )

        summary_lines = [
            f"Matched {len(matched_records)} deterministic slice record(s) from {slices_path.as_posix()}:"
        ]
        for rec in matched_records:
            summary_lines.append(f"- {json.dumps(rec, sort_keys=True)}")

        return RagResponse(
            question=cleaned,
            route="deterministic_slice",
            answer="\n".join(summary_lines),
            refused=False,
            refusal_reason=None,
            citations=[],
            slice_records=matched_records,
        )

    return answer_from_corpus(
        question=cleaned,
        chunks=chunks,
        top_k=top_k,
        min_score=min_score,
    )