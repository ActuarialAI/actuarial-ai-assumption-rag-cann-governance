from __future__ import annotations

import re
from typing import Iterable

from src.rag.contracts import Citation, RagResponse, SourceChunk
from src.rag.indexer import load_corpus_chunks

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "do",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


def tokenize(text: str) -> list[str]:
    """Normalize text into lowercase alphanumeric tokens without common stopwords."""
    tokens = _TOKEN_RE.findall(text.lower())
    return [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]


def score_chunk(query: str, chunk: SourceChunk) -> float:
    """Compute a deterministic lexical overlap score between query and chunk."""
    query_tokens = tokenize(query)
    if not query_tokens:
        return 0.0

    query_set = set(query_tokens)
    body_tokens = tokenize(chunk.text)
    heading_tokens = tokenize(chunk.section_heading)

    if not body_tokens and not heading_tokens:
        return 0.0

    body_set = set(body_tokens)
    heading_set = set(heading_tokens)

    body_overlap = len(query_set & body_set) / len(query_set)
    heading_overlap = len(query_set & heading_set) / len(query_set)

    # Reward exact term frequency in body plus a bonus for heading match and phrase match.
    freq_hits = sum(1 for tok in body_tokens if tok in query_set)
    density_bonus = min(0.25, freq_hits * 0.03)
    heading_bonus = 0.20 * heading_overlap
    phrase_bonus = 0.15 if query.strip().lower() in chunk.text.lower() and len(query.strip()) > 4 else 0.0

    raw_score = (0.65 * body_overlap) + heading_bonus + density_bonus + phrase_bonus
    return round(min(1.0, raw_score), 6)


def retrieve_chunks(
    query: str,
    chunks: Iterable[SourceChunk],
    top_k: int = 3,
    min_score: float = 0.15,
) -> list[SourceChunk]:
    """Return top-matching SourceChunk items above min_score in deterministic order."""
    if top_k <= 0:
        return []

    scored: list[SourceChunk] = []
    for chunk in chunks:
        s = score_chunk(query, chunk)
        if s >= min_score:
            scored.append(
                SourceChunk(
                    chunk_id=chunk.chunk_id,
                    source_path=chunk.source_path,
                    section_heading=chunk.section_heading,
                    text=chunk.text,
                    score=s,
                )
            )

    scored.sort(key=lambda item: (-item.score, item.source_path, item.chunk_id))
    return scored[:top_k]


def build_citations(chunks: Iterable[SourceChunk]) -> list[Citation]:
    """Convert scored chunks into Citation entries."""
    return [
        Citation(
            source_path=c.source_path,
            section_heading=c.section_heading,
            chunk_id=c.chunk_id,
            score=c.score,
        )
        for c in chunks
    ]


def answer_from_corpus(
    question: str,
    chunks: Iterable[SourceChunk] | None = None,
    top_k: int = 3,
    min_score: float = 0.15,
) -> RagResponse:
    """Retrieve corpus chunks for a question and return a cited answer or explicit refusal."""
    cleaned_question = question.strip()
    if not cleaned_question:
        return RagResponse(
            question=question,
            route="refusal",
            answer="Refused: no question was provided to ground against the corpus.",
            refused=True,
            refusal_reason="Empty query.",
            citations=[],
        )

    corpus_chunks = list(chunks) if chunks is not None else load_corpus_chunks()
    matched = retrieve_chunks(
        query=cleaned_question,
        chunks=corpus_chunks,
        top_k=top_k,
        min_score=min_score,
    )

    if not matched:
        return RagResponse(
            question=cleaned_question,
            route="refusal",
            answer=(
                "Refused: insufficient supporting evidence found in the indexed corpus "
                f"for '{cleaned_question}'."
            ),
            refused=True,
            refusal_reason=f"No retrieved chunk met min_score={min_score:.2f}.",
            citations=[],
        )

    citations = build_citations(matched)
    excerpts = "\n\n".join(
        f"[{c.source_path} — {c.section_heading} ({c.chunk_id}, score={c.score:.2f})]\n{c.text}"
        for c in matched
    )

    return RagResponse(
        question=cleaned_question,
        route="corpus_rag",
        answer=excerpts,
        refused=False,
        refusal_reason=None,
        citations=citations,
    )