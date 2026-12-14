"""Inspect feature specs, slice-level lapse rates, and exposure-weighted A/E across splits."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from scripts.compare_models_ae import _split_panel
from src.data.synthetic_panel import generate_synthetic_panel
from src.features.lapse_features import build_lapse_features
from src.models.glm_model import DEFAULT_GLM_FEATURES, DynamicLapseGLM

PROJECT_NAME = "actuarial-ai-assumption-rag-cann-governance"
PRED_COLS = ["pred_glm", "pred_lgbm", "pred_cann"]
AE_COLS = ["ae_glm", "ae_lgbm", "ae_cann"]
SLICE_COLS = ["itm_bucket", "duration_band", "age_band"]
DEFAULT_DOC_PATH = ROOT / "docs" / "lapse_model_slices_ae.md"
DEFAULT_JSONL_PATH = ROOT / "docs" / "lapse_model_slices.jsonl"


def _fit_and_score_splits_in_subprocess(
    model_name: str,
    payload_path: Path,
    out_npz: Path,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Fit on train (with optional val early stopping) and score all sets in a subprocess."""
    code = f"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path({str(ROOT)!r})
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.lapse_features import build_lapse_features
from src.models.glm_model import DEFAULT_GLM_FEATURES, DynamicLapseGLM

cfg = json.loads(Path({str(payload_path)!r}).read_text())
raw_df = pd.read_parquet(cfg["raw_path"])
panel_df, spec = build_lapse_features(raw_df, include_spec=True)
panel_df = panel_df.reset_index(drop=True)

train_pos = cfg["train_pos"]
val_pos = cfg["val_pos"]
test_pos = cfg["test_pos"]

train_df = panel_df.iloc[train_pos].reset_index(drop=True)
val_df = panel_df.iloc[val_pos].reset_index(drop=True) if len(val_pos) > 0 else None
test_df = panel_df.iloc[test_pos].reset_index(drop=True) if len(test_pos) > 0 else None

model_name = {model_name!r}
seed = int({seed})

if model_name == "lgbm":
    from src.models.lgbm_model import MonotonicLapseLGBM

    model = MonotonicLapseLGBM.from_feature_spec(spec).fit(train_df, val_df=val_df)
elif model_name == "cann":
    import torch
    torch.set_num_threads(1)
    from src.models.cann_model import DynamicLapseCANN

    glm = DynamicLapseGLM(DEFAULT_GLM_FEATURES).fit(train_df)
    model = DynamicLapseCANN.from_feature_spec(
        glm,
        spec,
        random_state=seed,
        device="cpu",
    ).fit(train_df, val_df=val_df)
else:
    raise ValueError(f"Unsupported model: {{model_name}}")

preds: dict[str, np.ndarray] = {{
    "full_panel": np.asarray(model.predict_proba(panel_df), dtype=np.float64),
    "train": np.asarray(model.predict_proba(train_df), dtype=np.float64),
}}
if val_df is not None and not val_df.empty:
    preds["val"] = np.asarray(model.predict_proba(val_df), dtype=np.float64)
if test_df is not None and not test_df.empty:
    preds["test"] = np.asarray(model.predict_proba(test_df), dtype=np.float64)

np.savez({str(out_npz)!r}, **preds)
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    npz = np.load(out_npz)
    return {key: np.asarray(npz[key], dtype=np.float64) for key in npz.files}


def _split_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Compute overall exposure, weighted actual rate, and split-level A/E ratios."""
    exp = df["exposure"].astype(np.float64)
    total_exp = float(exp.sum())
    actual_lapses = float((df["lapse_indicator"].astype(np.float64) * exp).sum())
    overall_rate = actual_lapses / total_exp if total_exp > 0 else 0.0

    metrics: dict[str, float] = {
        "n_rows": float(len(df)),
        "total_exposure": total_exp,
        "actual_rate": overall_rate,
    }
    for pcol in PRED_COLS:
        ae_col = pcol.replace("pred_", "ae_")
        exp_lapses = float((df[pcol].astype(np.float64) * exp).sum())
        metrics[ae_col] = (actual_lapses / exp_lapses) if exp_lapses > 0 else np.nan
    return metrics


def _build_slice_summary(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Build slice summary table with exposure, mean lapse rates, and exposure-weighted A/E."""
    exp = df["exposure"].astype(np.float64)
    act_exp = df["lapse_indicator"].astype(np.float64) * exp

    work = df.assign(_exp=exp, _act_exp=act_exp)
    for pcol in PRED_COLS:
        work[f"_exp_{pcol}"] = df[pcol].astype(np.float64) * exp

    agg_cols = ["_exp", "_act_exp"] + [f"_exp_{pcol}" for pcol in PRED_COLS]
    grouped = work.groupby(col, observed=False)[agg_cols].sum()

    summary = pd.DataFrame(index=grouped.index)
    summary["exposure"] = grouped["_exp"].round(1)
    summary["lapse_indicator"] = df.groupby(col, observed=False)["lapse_indicator"].mean()
    for pcol in PRED_COLS:
        summary[pcol] = df.groupby(col, observed=False)[pcol].mean()

    for pcol in PRED_COLS:
        ae_col = pcol.replace("pred_", "ae_")
        exp_lapses = grouped[f"_exp_{pcol}"]
        summary[ae_col] = np.where(
            exp_lapses > 0, grouped["_act_exp"] / exp_lapses, np.nan
        )

    rate_and_pred_cols = ["lapse_indicator"] + PRED_COLS
    summary[rate_and_pred_cols] = summary[rate_and_pred_cols].round(4)
    summary[AE_COLS] = summary[AE_COLS].round(3)
    return summary


def _credibility_tier(split_name: str, exposure: float) -> str:
    """Classify exposure credibility by split scale so small-sample slices are flagged."""
    if split_name == "train":
        if exposure >= 15000.0:
            return "high"
        if exposure >= 8500.0:
            return "medium"
        return "low_credibility_watch"
    if split_name == "full_panel":
        if exposure >= 20000.0:
            return "high"
        if exposure >= 12000.0:
            return "medium"
        return "low_credibility_watch"
    # val and test splits (typically 15,000 rows each)
    if exposure >= 4000.0:
        return "high"
    if exposure >= 2000.0:
        return "medium"
    return "low_credibility_watch"


def _model_comparison_note(
    split_name: str,
    slice_dim: str,
    slice_value: str,
    exposure: float,
    credibility_tier: str,
    ae_glm: float,
    ae_lgbm: float,
    ae_cann: float,
) -> str:
    """Build a concise, deterministic governance note comparing GLM, LGBM, and CANN."""
    cann_vs_glm = ae_cann - ae_glm
    lgbm_vs_cann = ae_lgbm - ae_cann

    parts: list[str] = [
        f"In {split_name} for {slice_dim}={slice_value} (exposure={exposure:.1f}, tier={credibility_tier}), "
        f"A/E ratios are GLM={ae_glm:.3f}, LGBM={ae_lgbm:.3f}, CANN={ae_cann:.3f}."
    ]

    if abs(cann_vs_glm) <= 0.015:
        parts.append("CANN remains closely aligned with GLM.")
    elif cann_vs_glm > 0.015:
        parts.append("CANN runs slightly below GLM prediction levels relative to actuals.")
    else:
        parts.append("CANN runs slightly above GLM prediction levels relative to actuals.")

    if lgbm_vs_cann > 0.05:
        parts.append("Monotonic LGBM yields lower predicted rates than CANN/GLM (higher A/E), consistent with smoothing.")
    elif lgbm_vs_cann < -0.05:
        parts.append("Monotonic LGBM yields higher predicted rates than CANN/GLM (lower A/E).")

    if credibility_tier == "low_credibility_watch":
        parts.append("Treat deviations cautiously due to smaller slice exposure.")

    return " ".join(parts)


def _print_slice_tables(name: str, df: pd.DataFrame, group_cols: list[str]) -> None:
    """Print split totals, lapse rates, and exposure-weighted A/E ratios to stdout."""
    m = _split_metrics(df)
    print(
        f"\n==================== {name} "
        f"(n={int(m['n_rows']):,}, exp={m['total_exposure']:,.1f}, "
        f"actual_rate={m['actual_rate']:.4f}, "
        f"ae_glm={m['ae_glm']:.3f}, ae_lgbm={m['ae_lgbm']:.3f}, ae_cann={m['ae_cann']:.3f}) "
        f"===================="
    )
    for col in group_cols:
        if col not in df.columns:
            print(f"[Skipping '{col}': column not in DataFrame]")
            continue
        summary = _build_slice_summary(df, col)
        print(f"\nSlice summary (rates & exposure-weighted A/E) by {col} [{name}]:")
        print(summary.to_string())


def _df_to_markdown_table(df: pd.DataFrame, index_name: str) -> str:
    """Format a slice summary DataFrame as a GitHub-flavored Markdown table."""
    cols = [index_name] + list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    separator = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows: list[str] = []
    for idx, row in df.iterrows():
        formatted_vals: list[str] = [str(idx)]
        for col_name in df.columns:
            val = row[col_name]
            if col_name == "exposure":
                formatted_vals.append(f"{float(val):.1f}")
            elif col_name in AE_COLS:
                formatted_vals.append(f"{float(val):.3f}" if pd.notna(val) else "nan")
            else:
                formatted_vals.append(f"{float(val):.4f}" if pd.notna(val) else "nan")
        rows.append("| " + " | ".join(formatted_vals) + " |")
    return "\n".join([header, separator, *rows])


def _write_markdown_report(
    output_path: Path,
    splits: dict[str, pd.DataFrame],
    group_cols: list[str],
    seed: int,
) -> None:
    """Write slice rate and exposure-weighted A/E tables across splits to a Markdown file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# Lapse Model Slice Rates & Exposure-Weighted A/E Summary",
        "",
        f"Generated by `scripts/inspect_all_models_slices_trainset.py` (`seed={seed}`).",
        "",
        "## Split Overview",
        "",
        "| split | rows | exposure | actual_rate | ae_glm | ae_lgbm | ae_cann |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    for split_name, split_df in splits.items():
        m = _split_metrics(split_df)
        lines.append(
            f"| {split_name} | {int(m['n_rows']):,} | {m['total_exposure']:.1f} | "
            f"{m['actual_rate']:.4f} | {m['ae_glm']:.3f} | {m['ae_lgbm']:.3f} | {m['ae_cann']:.3f} |"
        )

    for split_name, split_df in splits.items():
        lines.extend(["", f"## {split_name}"])
        for col in group_cols:
            if col not in split_df.columns:
                continue
            summary = _build_slice_summary(split_df, col)
            lines.extend([
                "",
                f"### By `{col}` (`{split_name}`)",
                "",
                _df_to_markdown_table(summary, col),
            ])

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_jsonl_records(
    output_path: Path,
    splits: dict[str, pd.DataFrame],
    group_cols: list[str],
    seed: int,
) -> int:
    """Write self-contained JSONL slice A/E records with credibility tiers and model notes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []

    for split_name, split_df in splits.items():
        for col in group_cols:
            if col not in split_df.columns:
                continue
            summary = _build_slice_summary(split_df, col)
            for slice_val, row in summary.iterrows():
                slice_label = str(slice_val)
                exposure = float(row["exposure"])
                tier = _credibility_tier(split_name, exposure)
                ae_glm = float(row["ae_glm"])
                ae_lgbm = float(row["ae_lgbm"])
                ae_cann = float(row["ae_cann"])

                record: dict[str, object] = {
                    "record_id": f"lapse_ae_seed{seed}_{split_name}_{col}_{slice_label}",
                    "project": PROJECT_NAME,
                    "seed": seed,
                    "split": split_name,
                    "slice_dim": col,
                    "slice_value": slice_label,
                    "exposure": round(exposure, 1),
                    "credibility_tier": tier,
                    "actual_rate": float(row["lapse_indicator"]),
                    "pred_rates": {
                        "glm": float(row["pred_glm"]),
                        "lgbm": float(row["pred_lgbm"]),
                        "cann": float(row["pred_cann"]),
                    },
                    "ae_ratios": {
                        "glm": ae_glm,
                        "lgbm": ae_lgbm,
                        "cann": ae_cann,
                    },
                    "model_deltas": {
                        "cann_minus_glm": round(ae_cann - ae_glm, 3),
                        "lgbm_minus_cann": round(ae_lgbm - ae_cann, 3),
                        "lgbm_minus_glm": round(ae_lgbm - ae_glm, 3),
                    },
                    "governance_note": _model_comparison_note(
                        split_name=split_name,
                        slice_dim=col,
                        slice_value=slice_label,
                        exposure=exposure,
                        credibility_tier=tier,
                        ae_glm=ae_glm,
                        ae_lgbm=ae_lgbm,
                        ae_cann=ae_cann,
                    ),
                }
                records.append(record)

    payload = "\n".join(json.dumps(rec) for rec in records) + ("\n" if records else "")
    output_path.write_text(payload, encoding="utf-8")
    return len(records)


def main(
    seed: int = 42,
    doc_path: Path = DEFAULT_DOC_PATH,
    jsonl_path: Path = DEFAULT_JSONL_PATH,
) -> None:
    raw_df = generate_synthetic_panel().reset_index(drop=True)
    panel_df, spec = build_lapse_features(raw_df, include_spec=True)
    panel_df = panel_df.reset_index(drop=True)
    panel_df["_panel_pos"] = np.arange(len(panel_df), dtype=np.int64)

    train_split, val_split, test_split = _split_panel(panel_df, seed=seed)

    train_pos = train_split["_panel_pos"].to_numpy(dtype=np.int64)
    val_pos = val_split["_panel_pos"].to_numpy(dtype=np.int64)
    test_pos = test_split["_panel_pos"].to_numpy(dtype=np.int64)

    train_set = set(train_pos.tolist())
    val_set = set(val_pos.tolist())
    test_set = set(test_pos.tolist())
    assert len(train_set & val_set) == 0, "train_pos and val_pos overlap in panel_df"
    assert len(train_set & test_set) == 0, "train_pos and test_pos overlap in panel_df"
    assert len(val_set & test_set) == 0, "val_pos and test_pos overlap in panel_df"

    panel_df = panel_df.drop(columns=["_panel_pos"])
    train_df = train_split.drop(columns=["_panel_pos"]).reset_index(drop=True)
    val_df = val_split.drop(columns=["_panel_pos"]).reset_index(drop=True)
    test_df = test_split.drop(columns=["_panel_pos"]).reset_index(drop=True)

    print("All panel columns:", list(panel_df.columns))
    print("DEFAULT_GLM_FEATURES:", DEFAULT_GLM_FEATURES)
    print("spec.feature_cols:", getattr(spec, "feature_cols", None))
    print(
        "monotone_constraints:",
        getattr(spec, "monotone_constraints", getattr(spec, "monotonic_cst", None)),
    )
    print(
        f"Split row counts -> train: {len(train_pos):,}, val: {len(val_pos):,}, "
        f"test: {len(test_pos):,}, overlap: 0"
    )

    glm = DynamicLapseGLM(DEFAULT_GLM_FEATURES).fit(train_df)
    splits: dict[str, pd.DataFrame] = {
        "full_panel": panel_df.copy(),
        "train": train_df.copy(),
    }
    if not val_df.empty:
        splits["val"] = val_df.copy()
    if not test_df.empty:
        splits["test"] = test_df.copy()

    for split_df in splits.values():
        split_df["pred_glm"] = glm.predict_proba(split_df)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        raw_path = tmp / "raw_panel.parquet"
        raw_df.to_parquet(raw_path, index=False)

        payload_path = tmp / "splits.json"
        payload_path.write_text(
            json.dumps(
                {
                    "raw_path": str(raw_path),
                    "train_pos": train_pos.tolist(),
                    "val_pos": val_pos.tolist(),
                    "test_pos": test_pos.tolist(),
                }
            )
        )

        lgbm_preds = _fit_and_score_splits_in_subprocess(
            "lgbm", payload_path, tmp / "preds_lgbm.npz", seed=seed
        )
        cann_preds = _fit_and_score_splits_in_subprocess(
            "cann", payload_path, tmp / "preds_cann.npz", seed=seed
        )

        for split_name, split_df in splits.items():
            if split_name in lgbm_preds:
                split_df["pred_lgbm"] = lgbm_preds[split_name]
            if split_name in cann_preds:
                split_df["pred_cann"] = cann_preds[split_name]

    for split_name, split_df in splits.items():
        _print_slice_tables(split_name, split_df, SLICE_COLS)

    _write_markdown_report(doc_path, splits, SLICE_COLS, seed=seed)
    n_records = _write_jsonl_records(jsonl_path, splits, SLICE_COLS, seed=seed)
    print(f"\nExported Markdown slice report to: {doc_path}")
    print(f"Exported {n_records} JSONL slice records to: {jsonl_path}")


if __name__ == "__main__":
    main()