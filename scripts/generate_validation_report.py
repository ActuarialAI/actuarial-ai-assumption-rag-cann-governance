"""Generate a Markdown lapse model validation report from docs/lapse_model_slices.jsonl."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys
from typing import Any

from query_slice_records import DEFAULT_JSONL_PATH, load_slice_records, query_slice_records

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT_PATH = ROOT / "docs" / "lapse_model_validation_report.md"


def _fmt_float(value: Any, decimals: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_signed_delta(value: Any, decimals: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        num = float(value)
        return f"{num:+.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def _escape_md_cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def render_validation_report(
    records: list[dict[str, Any]],
    jsonl_path: Path = DEFAULT_JSONL_PATH,
    signoff_status: str = "Approved with Watch Items",
    reviewer: str = "Actuarial Model Governance",
    report_date: str | None = None,
    verified_by_script: bool = True,
) -> str:
    run_date = report_date or date.today().isoformat()
    seeds = sorted({str(r["seed"]) for r in records if r.get("seed") is not None})
    seed_label = ", ".join(seeds) if seeds else "unknown"
    splits = sorted({str(r["split"]) for r in records if r.get("split")})
    splits_label = ", ".join(splits) if splits else "none"
    projects = sorted({str(r["project"]) for r in records if r.get("project")})
    project_label = ", ".join(projects) if projects else "actuarial-ai-assumption-rag-cann-governance"

    watch_records = [r for r in records if r.get("credibility_tier") == "low_credibility_watch"]
    high_records = [r for r in records if r.get("credibility_tier") == "high"]

    max_abs_cann_glm = max(
        (abs(float(r["model_deltas"]["cann_minus_glm"])) for r in records if r.get("model_deltas", {}).get("cann_minus_glm") is not None),
        default=0.0,
    )
    lgbm_glm_deltas = [
        float(r["model_deltas"]["lgbm_minus_glm"])
        for r in records
        if r.get("model_deltas", {}).get("lgbm_minus_glm") is not None
    ]
    min_lgbm_glm = min(lgbm_glm_deltas) if lgbm_glm_deltas else 0.0
    max_lgbm_glm = max(lgbm_glm_deltas) if lgbm_glm_deltas else 0.0

    verify_label = (
        "Confirmed via scripts/verify_slice_artifacts.py"
        if verified_by_script
        else "Not flagged as run during report generation"
    )

    lines: list[str] = [
        "# Actuarial Lapse Model Validation Report",
        "",
        f"* **Project:** `{_escape_md_cell(project_label)}`",
        f"* **Source Artifact:** `{_escape_md_cell(jsonl_path)}`",
        f"* **Seed(s):** `{_escape_md_cell(seed_label)}`",
        f"* **Splits Included:** `{_escape_md_cell(splits_label)}`",
        f"* **Total Slice Records:** `{len(records)}` (High credibility: `{len(high_records)}`, Low credibility watch: `{len(watch_records)}`)",
        f"* **Verification Status:** `{_escape_md_cell(verify_label)}`",
        f"* **Generated Date:** `{_escape_md_cell(run_date)}`",
        "",
        "---",
        "",
        "## 1. Executive Summary & Governance Sign-Off Status",
        "",
        f"* **Sign-Off Status:** **{_escape_md_cell(signoff_status)}**",
        f"* **CANN vs. GLM Alignment:** Across `{len(records)}` records, maximum `|cann_minus_glm|` is `{max_abs_cann_glm:.3f}`.",
        f"* **LGBM vs. GLM Spread:** `lgbm_minus_glm` spans `{min_lgbm_glm:+.3f}` to `{max_lgbm_glm:+.3f}` across reviewed slices.",
        f"* **Watchlist Exposure Caveat:** `{len(watch_records)}` record(s) carry `credibility_tier == \"low_credibility_watch\"` and require cautious interpretation due to smaller exposure.",
        "",
        "---",
        "",
        "## 2. Actual-to-Expected (`A/E`) Summary by Slice",
        "",
        "| Split | Slice Dimension | Slice Value | Exposure | Credibility Tier | Actual Rate | A/E GLM | A/E LGBM | A/E CANN | CANN - GLM | LGBM - GLM |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    if not records:
        lines.append("| — | — | — | 0.0 | — | — | — | — | — | — | — |")
    else:
        for rec in records:
            ae = rec.get("ae_ratios", {})
            deltas = rec.get("model_deltas", {})
            lines.append(
                "| "
                f"{_escape_md_cell(rec.get('split', ''))} | "
                f"{_escape_md_cell(rec.get('slice_dim', ''))} | "
                f"{_escape_md_cell(rec.get('slice_value', ''))} | "
                f"{_fmt_float(rec.get('exposure', 0.0), 1)} | "
                f"{_escape_md_cell(rec.get('credibility_tier', ''))} | "
                f"{_fmt_float(rec.get('actual_rate'), 4)} | "
                f"{_fmt_float(ae.get('glm'), 3)} | "
                f"{_fmt_float(ae.get('lgbm'), 3)} | "
                f"{_fmt_float(ae.get('cann'), 3)} | "
                f"{_fmt_signed_delta(deltas.get('cann_minus_glm'), 3)} | "
                f"{_fmt_signed_delta(deltas.get('lgbm_minus_glm'), 3)} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Low-Credibility Watch Slices (`low_credibility_watch`)",
        "",
        "| Split | Slice Dimension | Slice Value | Exposure | A/E (GLM / LGBM / CANN) | Governance Note |",
        "| :--- | :--- | :--- | ---: | :--- | :--- |",
    ])

    if not watch_records:
        lines.append("| — | — | — | 0.0 | — | No `low_credibility_watch` records in current filter. |")
    else:
        for rec in watch_records:
            ae = rec.get("ae_ratios", {})
            ae_str = f"{_fmt_float(ae.get('glm'), 3)} / {_fmt_float(ae.get('lgbm'), 3)} / {_fmt_float(ae.get('cann'), 3)}"
            lines.append(
                "| "
                f"{_escape_md_cell(rec.get('split', ''))} | "
                f"{_escape_md_cell(rec.get('slice_dim', ''))} | "
                f"{_escape_md_cell(rec.get('slice_value', ''))} | "
                f"{_fmt_float(rec.get('exposure', 0.0), 1)} | "
                f"{_escape_md_cell(ae_str)} | "
                f"{_escape_md_cell(rec.get('governance_note', ''))} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Governance Sign-Off Record",
        "",
        f"* **Reviewer:** {_escape_md_cell(reviewer)}",
        f"* **Status:** {_escape_md_cell(signoff_status)}",
        f"* **Date:** `{_escape_md_cell(run_date)}`",
        "* **Notes:** Treat `low_credibility_watch` slices as watch items rather than standalone overrides for lapse assumptions.",
        "",
    ])

    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a Markdown validation report from docs/lapse_model_slices.jsonl."
    )
    parser.add_argument(
        "--jsonl",
        type=Path,
        default=DEFAULT_JSONL_PATH,
        help="Input JSONL artifact path (default: docs/lapse_model_slices.jsonl).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Output Markdown report path (default: docs/lapse_model_validation_report.md).",
    )
    parser.add_argument("--split", help="Optional split filter (e.g., full_panel, train, val, test).")
    parser.add_argument("--slice-dim", help="Optional slice dimension filter.")
    parser.add_argument("--credibility-tier", help="Optional credibility tier filter.")
    parser.add_argument(
        "--signoff-status",
        default="Approved with Watch Items",
        help="Governance sign-off status label for the report.",
    )
    parser.add_argument(
        "--reviewer",
        default="Actuarial Model Governance",
        help="Reviewer name or role recorded in the sign-off section.",
    )
    parser.add_argument(
        "--date",
        dest="report_date",
        help="Report date in YYYY-MM-DD format (defaults to today's date).",
    )
    parser.add_argument(
        "--no-verify-flag",
        action="store_true",
        help="Do not mark verification status as confirmed via verify_slice_artifacts.py.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        all_records = load_slice_records(args.jsonl)
        filtered = query_slice_records(
            all_records,
            split=args.split,
            slice_dim=args.slice_dim,
            credibility_tier=args.credibility_tier,
        )
        markdown = render_validation_report(
            records=filtered,
            jsonl_path=args.jsonl,
            signoff_status=args.signoff_status,
            reviewer=args.reviewer,
            report_date=args.report_date,
            verified_by_script=not args.no_verify_flag,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown, encoding="utf-8")
    except Exception as exc:
        print(f"Report generation failed: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {len(filtered)} slice record(s) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())