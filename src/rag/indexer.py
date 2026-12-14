from __future__ import annotations

import hashlib
import re
from pathlib import Path

from src.rag.contracts import SourceChunk

DEFAULT_CORPUS_DIR = Path("data/corpus")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def _make_chunk_id(source_path: str, section_heading: str, index: int, text: str) -> str:
    digest = hashlib.sha256(
        f"{source_path}|{section_heading}|{index}|{text}".encode("utf-8")
    ).hexdigest()[:12]
    return f"chk_{digest}"


def _split_blocks(text: str, max_chars: int = 900) -> list[str]:
    """Split section body into deterministic blocks bounded by max_chars."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    if not paragraphs:
        return []

    blocks: list[str] = []
    current = ""
    for para in paragraphs:
        if not current:
            current = para
        elif len(current) + 2 + len(para) <= max_chars:
            current = f"{current}\n\n{para}"
        else:
            blocks.append(current)
            current = para
    if current:
        blocks.append(current)
    return blocks


def chunk_markdown_text(
    markdown_text: str,
    source_path: str,
    max_chars: int = 900,
) -> list[SourceChunk]:
    """Parse markdown into deterministic SourceChunk records by heading and paragraph block."""
    lines = markdown_text.splitlines()
    current_heading = Path(source_path).stem
    body_lines: list[str] = []
    sections: list[tuple[str, str]] = []

    for line in lines:
        match = _HEADING_RE.match(line)
        if match:
            if body_lines:
                sections.append((current_heading, "\n".join(body_lines).strip()))
                body_lines = []
            current_heading = match.group(2).strip() or Path(source_path).stem
        else:
            body_lines.append(line)

    if body_lines:
        sections.append((current_heading, "\n".join(body_lines).strip()))

    chunks: list[SourceChunk] = []
    block_index = 0
    for heading, section_text in sections:
        for block in _split_blocks(section_text, max_chars=max_chars):
            chunks.append(
                SourceChunk(
                    chunk_id=_make_chunk_id(source_path, heading, block_index, block),
                    source_path=source_path,
                    section_heading=heading,
                    text=block,
                    score=0.0,
                )
            )
            block_index += 1

    return chunks


def load_corpus_chunks(
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    max_chars: int = 900,
) -> list[SourceChunk]:
    """Load and chunk all *.md files in corpus_dir in deterministic path order."""
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    md_files = sorted(
        (p for p in corpus_dir.iterdir() if p.is_file() and p.suffix.lower() == ".md"),
        key=lambda p: p.as_posix(),
    )
    if not md_files:
        raise ValueError(f"No markdown files found in corpus directory: {corpus_dir}")

    all_chunks: list[SourceChunk] = []
    for md_path in md_files:
        content = md_path.read_text(encoding="utf-8")
        all_chunks.extend(
            chunk_markdown_text(
                markdown_text=content,
                source_path=md_path.as_posix(),
                max_chars=max_chars,
            )
        )
    return all_chunks