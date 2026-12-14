"""Verify consistency between docs/lapse_model_slices.jsonl and docs/lapse_model_slices_ae.md."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSONL_PATH = ROOT / "docs" / "lapse_model_slices.jsonl"
DEFAULT_MD_PATH = ROOT / "docs" / "lapse_model_slices_ae.md"

SECTION_RE = re.compile(r"^### By `([^`]+)` \(`([^`]+)`\)$")
VALID_TIERS = {"high", "medium", "low_credibility_watch"}
REQUIRED_KEYS = {
    "record_id",
    "project",
    "seed",
    "split",
    "slice_dim",
    "slice_value",
    "exposure",
    "credibility_tier",
    "actual_rate",
    "pred_rates",
    "ae_ratios",
    "model_deltas",
    "governance_note",
}


def _load_jsonl_records(jsonl_path: Path) -> list[dict]:
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Missing JSONL file: {jsonl_path}")

    records: list[dict] = []
    for line_num, raw_line in enumerate(
        jsonl_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        missing = REQUIRED_KEYS - set(rec.keys())
        if missing:
            raise ValueError(f"Line {line_num} missing keys: {sorted(missing)}")
        if rec["credibility_tier"] not in VALID_TIERS:
            raise ValueError(
                f"Line {line_num} invalid credibility_tier: {rec['credibility_tier']}"
            )
        records.append(rec)
    return records


def _parse_markdown_slice_rows(md_path: Path) -> dict[tuple[str, str, str], dict]:
    if not md_path.exists():
        raise FileNotFoundError(f"Missing Markdown file: {md_path}")

    current_dim: str | None = None
    current_split: str | None = None
    headers: list[str] = []
    parsed: dict[tuple[str, str, str], dict] = {}

    for raw_line in md_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        sec_match = SECTION_RE.match(line)
        if sec_match:
            current_dim, current_split = sec_match.group(1), sec_match.group(2)
            headers = []
            continue

        if current_dim is None or current_split is None or not line.startswith("|"):
            continue

        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if set("".join(cells)) <= {"-", ":"}:
            continue

        if not headers:
            headers = cells
            continue

        row_map = dict(zip(headers, cells))
        slice_val = row_map[current_dim]
        key = (current_split, current_dim, slice_val)
        parsed[key] = {
            "exposure": float(row_map["exposure"]),
            "actual_rate": float(row_map["lapse_indicator"]),
            "pred_glm": float(row_map["pred_glm"]),
            "pred_lgbm": float(row_map["pred_lgbm"]),
            "pred_cann": float(row_map["pred_cann"]),
            "ae_glm": float(row_map["ae_glm"]),
            "ae_lgbm": float(row_map["ae_lgbm"]),
            "ae_cann": float(row_map["ae_cann"]),
        }

    return parsed


def verify_artifacts(
    jsonl_path: Path = DEFAULT_JSONL_PATH,
    md_path: Path = DEFAULT_MD_PATH,
    tol: float = 1e-6,
) -> None:
    records = _load_jsonl_records(jsonl_path)
    md_rows = _parse_markdown_slice_rows(md_path)

    if len(records) != len(md_rows):
        raise AssertionError(
            f"Record count mismatch: JSONL has {len(records)} rows, "
            f"Markdown slice tables have {len(md_rows)} rows."
        )

    seen_keys: set[tuple[str, str, str]] = set()
    for rec in records:
        key = (rec["split"], rec["slice_dim"], rec["slice_value"])
        if key in seen_keys:
            raise AssertionError(f"Duplicate JSONL record for key: {key}")
        seen_keys.add(key)

        if key not in md_rows:
            raise AssertionError(f"JSONL key missing from Markdown tables: {key}")

        md_row = md_rows[key]
        checks = {
            "exposure": (float(rec["exposure"]), md_row["exposure"]),
            "actual_rate": (float(rec["actual_rate"]), md_row["actual_rate"]),
            "pred_glm": (float(rec["pred_rates"]["glm"]), md_row["pred_glm"]),
            "pred_lgbm": (float(rec["pred_rates"]["lgbm"]), md_row["pred_lgbm"]),
            "pred_cann": (float(rec["pred_rates"]["cann"]), md_row["pred_cann"]),
            "ae_glm": (float(rec["ae_ratios"]["glm"]), md_row["ae_glm"]),
            "ae_lgbm": (float(rec["ae_ratios"]["lgbm"]), md_row["ae_lgbm"]),
            "ae_cann": (float(rec["ae_ratios"]["cann"]), md_row["ae_cann"]),
        }
        for field_name, (jsonl_val, md_val) in checks.items():
            if abs(jsonl_val - md_val) > tol:
                raise AssertionError(
                    f"Mismatch on {key} [{field_name}]: "
                    f"JSONL={jsonl_val} vs Markdown={md_val}"
                )

    print(
        f"Verified {len(records)} slice records: JSONL and Markdown match "
        f"within tolerance {tol}."
    )


def main() -> int:
    try:
        verify_artifacts()
    except Exception as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())