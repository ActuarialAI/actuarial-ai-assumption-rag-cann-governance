"""Filter and inspect slice records from docs/lapse_model_slices.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSONL_PATH = ROOT / "docs" / "lapse_model_slices.jsonl"


def load_slice_records(jsonl_path: Path = DEFAULT_JSONL_PATH) -> list[dict[str, Any]]:
    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL artifact not found: {jsonl_path}")

    records: list[dict[str, Any]] = []
    for line_num, raw_line in enumerate(
        jsonl_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_num} of {jsonl_path}: {exc}") from exc
    return records


def query_slice_records(
    records: list[dict[str, Any]],
    split: str | None = None,
    slice_dim: str | None = None,
    credibility_tier: str | None = None,
    slice_value: str | None = None,
    min_exposure: float | None = None,
) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    for rec in records:
        if split is not None and rec.get("split") != split:
            continue
        if slice_dim is not None and rec.get("slice_dim") != slice_dim:
            continue
        if credibility_tier is not None and rec.get("credibility_tier") != credibility_tier:
            continue
        if slice_value is not None and rec.get("slice_value") != slice_value:
            continue
        if min_exposure is not None and float(rec.get("exposure", 0.0)) < min_exposure:
            continue
        matches.append(rec)
    return matches


def format_record_summary(rec: dict[str, Any]) -> str:
    ae = rec.get("ae_ratios", {})
    slice_label = f"{rec.get('slice_dim')}={rec.get('slice_value')}"
    exposure = float(rec.get("exposure", 0.0))
    tier = rec.get("credibility_tier", "")
    note = rec.get("governance_note", "")

    header = (
        f"• [{rec.get('split')}] {slice_label:<28} "
        f"exp={exposure:7.1f}  "
        f"A/E: GLM={ae.get('glm')}, LGBM={ae.get('lgbm')}, CANN={ae.get('cann')}  "
        f"({tier})"
    )
    if note:
        return f"{header}\n    Note: {note}"
    return header


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query lapse model slice records from docs/lapse_model_slices.jsonl."
    )
    parser.add_argument(
        "--jsonl",
        type=Path,
        default=DEFAULT_JSONL_PATH,
        help="Path to JSONL slice file (default: docs/lapse_model_slices.jsonl).",
    )
    parser.add_argument("--split", help="Filter by split (e.g., full_panel, train, val, test).")
    parser.add_argument(
        "--slice-dim",
        help="Filter by slice dimension (e.g., itm_bucket, duration_band, age_band).",
    )
    parser.add_argument(
        "--credibility-tier",
        help="Filter by credibility tier (e.g., high, medium, low_credibility_watch).",
    )
    parser.add_argument("--slice-value", help="Filter by exact slice value label.")
    parser.add_argument(
        "--min-exposure",
        type=float,
        help="Keep records with exposure greater than or equal to this value.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print matching records as JSON lines instead of summary lines.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        records = load_slice_records(args.jsonl)
        matches = query_slice_records(
            records,
            split=args.split,
            slice_dim=args.slice_dim,
            credibility_tier=args.credibility_tier,
            slice_value=args.slice_value,
            min_exposure=args.min_exposure,
        )
    except Exception as exc:
        print(f"Query failed: {exc}", file=sys.stderr)
        return 1

    if not matches:
        print("No matching slice records found.")
        return 0

    for rec in matches:
        if args.json:
            print(json.dumps(rec))
        else:
            print(format_record_summary(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())