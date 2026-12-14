from __future__ import annotations

import json
from pathlib import Path

import pytest
import os
import subprocess
import sys

from src.rag.contracts import RagResponse, SourceChunk
from src.rag.indexer import chunk_markdown_text, load_corpus_chunks
from src.rag.retriever import answer_from_corpus, retrieve_chunks, score_chunk
from src.rag.router import load_slice_records, route_question


@pytest.fixture()
def sample_corpus_dir(tmp_path: Path) -> Path:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()

    (corpus_dir / "gmwb_lapse_and_rider_rules.md").write_text(
        "# GMWB Lapse and Rider Rules\n\n"
        "Surrender charges apply during the initial duration window.\n\n"
        "## Post-Surrender Shock\n\n"
        "Lapse rates often spike immediately after the surrender charge period ends.\n",
        encoding="utf-8",
    )

    (corpus_dir / "asop56_naic_governance_notes.md").write_text(
        "# ASOP 56 and NAIC Governance Notes\n\n"
        "Actuarial modeling requires documentation, validation, and governance controls.\n\n"
        "## Model Validation\n\n"
        "Review assumption setting, model limitations, and independent checks.\n",
        encoding="utf-8",
    )

    return corpus_dir


@pytest.fixture()
def sample_slices_path(tmp_path: Path) -> Path:
    slices_path = tmp_path / "lapse_model_slices.jsonl"
    rows = [
        {
            "slice_id": "slice_02",
            "cohort": "dur_8_cliff",
            "ae_ratio": 1.18,
            "low_credibility_watch": True,
        },
        {
            "slice_id": "slice_01",
            "cohort": "base_duration",
            "ae_ratio": 1.01,
            "low_credibility_watch": False,
        },
    ]
    slices_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    return slices_path


def test_chunking_determinism_and_stable_ids(sample_corpus_dir: Path) -> None:
    chunks_run_1 = load_corpus_chunks(sample_corpus_dir, max_chars=900)
    chunks_run_2 = load_corpus_chunks(sample_corpus_dir, max_chars=900)

    assert len(chunks_run_1) >= 4
    assert [c.chunk_id for c in chunks_run_1] == [c.chunk_id for c in chunks_run_2]
    assert [c.source_path for c in chunks_run_1] == [c.source_path for c in chunks_run_2]

    # Editing text or position should change the deterministic chunk ID.
    mutated = chunk_markdown_text(
        "# Model Validation\n\nUpdated validation text for testing ID stability.\n",
        source_path="data/corpus/asop56_naic_governance_notes.md",
    )
    original = chunk_markdown_text(
        "# Model Validation\n\nReview assumption setting, model limitations, and independent checks.\n",
        source_path="data/corpus/asop56_naic_governance_notes.md",
    )
    assert mutated[0].chunk_id != original[0].chunk_id


def test_lexical_scoring_and_deterministic_tie_order() -> None:
    c_low = SourceChunk(
        chunk_id="chk_b",
        source_path="data/corpus/b.md",
        section_heading="Unrelated Topic",
        text="General notes about unrelated items.",
    )
    c_high = SourceChunk(
        chunk_id="chk_a",
        source_path="data/corpus/a.md",
        section_heading="Model Validation",
        text="Model validation checks assumption setting and governance documentation.",
    )

    high_score = score_chunk("How does model validation work?", c_high)
    low_score = score_chunk("How does model validation work?", c_low)

    assert high_score > low_score
    assert high_score > 0.15

    hits = retrieve_chunks("model validation", [c_low, c_high], top_k=2, min_score=0.15)
    assert [h.chunk_id for h in hits] == ["chk_a"]


def test_refusal_on_low_score_or_empty_query(sample_corpus_dir: Path) -> None:
    chunks = load_corpus_chunks(sample_corpus_dir)

    low_match: RagResponse = answer_from_corpus(
        question="What is the recipe for sourdough bread?",
        chunks=chunks,
        min_score=0.15,
    )
    assert low_match.route == "refusal"
    assert low_match.refused is True
    assert low_match.refusal_reason is not None
    assert low_match.citations == []

    blank_match = answer_from_corpus(question="   ", chunks=chunks, min_score=0.15)
    assert blank_match.route == "refusal"
    assert blank_match.refused is True
    assert blank_match.citations == []


def test_routing_corpus_vs_deterministic_slice_and_refusal(
    sample_corpus_dir: Path,
    sample_slices_path: Path,
) -> None:
    chunks = load_corpus_chunks(sample_corpus_dir)
    records = load_slice_records(sample_slices_path)

    # Sorted deterministically by slice_id.
    assert [r["slice_id"] for r in records] == ["slice_01", "slice_02"]

    slice_resp = route_question(
        question="Show low_credibility_watch slices",
        chunks=chunks,
        records=records,
        slices_path=sample_slices_path,
    )
    assert slice_resp.route == "deterministic_slice"
    assert slice_resp.refused is False
    assert slice_resp.citations == []
    assert len(slice_resp.slice_records) == 1
    assert slice_resp.slice_records[0]["slice_id"] == "slice_02"

    prose_resp = route_question(
        question="What does ASOP 56 say about model validation?",
        chunks=chunks,
        records=records,
        slices_path=sample_slices_path,
    )
    assert prose_resp.route == "corpus_rag"
    assert prose_resp.refused is False
    assert prose_resp.slice_records == []
    assert len(prose_resp.citations) >= 1

    unmatched_slice_resp = route_question(
        question="Show A/E for nonexistent_cohort_999",
        chunks=chunks,
        records=records,
        slices_path=sample_slices_path,
    )
    assert unmatched_slice_resp.route == "refusal"
    assert unmatched_slice_resp.refused is True
    assert unmatched_slice_resp.slice_records == []





def test_cli_exit_codes_and_json_output(
    tmp_path: Path,
    sample_corpus_dir: Path,
    sample_slices_path: Path,
) -> None:
    script_path = Path("scripts/query_governance_rag.py")
    assert script_path.exists()

    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(repo_root) if not existing_pp else f"{repo_root}{os.pathsep}{existing_pp}"

    runner_script = tmp_path / "run_cli_fixture.py"
    runner_script.write_text(
        "from __future__ import annotations\n"
        "import sys\n"
        "from pathlib import Path\n"
        "import src.rag.retriever as retriever_mod\n"
        "import src.rag.router as router_mod\n"
        "from src.rag.indexer import load_corpus_chunks\n"
        "import scripts.query_governance_rag as cli\n\n"
        f"_CHUNKS = load_corpus_chunks(Path({str(sample_corpus_dir)!r}))\n"
        f"_SLICES_PATH = Path({str(sample_slices_path)!r})\n"
        "_ORIG_ANSWER = retriever_mod.answer_from_corpus\n\n"
        "def _patched_answer(question, chunks=None, top_k=3, min_score=0.15):\n"
        "    return _ORIG_ANSWER(\n"
        "        question=question,\n"
        "        chunks=_CHUNKS if chunks is None else chunks,\n"
        "        top_k=top_k,\n"
        "        min_score=min_score,\n"
        "    )\n\n"
        "retriever_mod.answer_from_corpus = _patched_answer\n"
        "router_mod.answer_from_corpus = _patched_answer\n\n"
        "sys.exit(cli.main(['--slices-path', str(_SLICES_PATH), *sys.argv[1:]]))\n",
        encoding="utf-8",
    )

    ok_proc = subprocess.run(
        [sys.executable, str(runner_script), "Show low_credibility_watch slices", "--json"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0
    ok_payload = json.loads(ok_proc.stdout)
    assert ok_payload["route"] == "deterministic_slice"
    assert ok_payload["refused"] is False
    assert len(ok_payload["slice_records"]) == 1

    refusal_proc = subprocess.run(
        [sys.executable, str(runner_script), "What is the recipe for sourdough bread?", "--json"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert refusal_proc.returncode == 2
    refusal_payload = json.loads(refusal_proc.stdout)
    assert refusal_payload["route"] == "refusal"
    assert refusal_payload["refused"] is True
    assert refusal_payload["citations"] == []