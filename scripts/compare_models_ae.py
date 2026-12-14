"""Compare GLM, Monotonic LightGBM, and CANN overall and grouped A/E ratios."""

from __future__ import annotations

import argparse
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

from src.actuarial.math_router import compute_ae_summary, compute_grouped_ae
from src.data.synthetic_panel import generate_synthetic_panel
from src.features.lapse_features import build_lapse_features


def _split_panel(df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Use explicit split column if present; otherwise split by policy_id or row order."""
    if "split" in df.columns:
        train_df = df[df["split"] == "train"].reset_index(drop=True)
        val_df = df[df["split"] == "val"].reset_index(drop=True)
        test_df = df[df["split"] == "test"].reset_index(drop=True)
        if not train_df.empty and not test_df.empty:
            return train_df, val_df, test_df

    if "policy_id" in df.columns:
        rng = np.random.default_rng(seed)
        unique_policies = np.sort(df["policy_id"].unique())
        shuffled = rng.permutation(unique_policies)
        n = len(shuffled)
        train_ids = set(shuffled[: int(0.70 * n)])
        val_ids = set(shuffled[int(0.70 * n) : int(0.85 * n)])
        train_df = df[df["policy_id"].isin(train_ids)].reset_index(drop=True)
        val_df = df[df["policy_id"].isin(val_ids)].reset_index(drop=True)
        test_df = df[~df["policy_id"].isin(train_ids | val_ids)].reset_index(drop=True)
        return train_df, val_df, test_df

    n = len(df)
    train_df = df.iloc[: int(0.70 * n)].reset_index(drop=True)
    val_df = df.iloc[int(0.70 * n) : int(0.85 * n)].reset_index(drop=True)
    test_df = df.iloc[int(0.85 * n) :].reset_index(drop=True)
    return train_df, val_df, test_df


def _run_model_worker(model_name: str, payload_path: Path, out_path: Path, seed: int) -> None:
    """Fit and score a single model in an isolated subprocess to prevent OpenMP collisions."""
    code = f"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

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

train_df = panel_df.iloc[cfg["train_idx"]].reset_index(drop=True)
val_idx = cfg["val_idx"]
val_df = panel_df.iloc[val_idx].reset_index(drop=True) if len(val_idx) > 0 else None
eval_df = panel_df.iloc[cfg["eval_idx"]].reset_index(drop=True)

model_name = {model_name!r}
seed = int({seed})

if model_name == "glm":
    glm = DynamicLapseGLM(DEFAULT_GLM_FEATURES).fit(train_df)
    probs = glm.predict_proba(eval_df)
elif model_name == "lgbm":
    from src.models.lgbm_model import MonotonicLapseLGBM
    lgbm = MonotonicLapseLGBM.from_feature_spec(spec).fit(train_df, val_df=val_df)
    probs = lgbm.predict_proba(eval_df)
elif model_name == "cann":
    import torch
    torch.set_num_threads(1)
    from src.models.cann_model import DynamicLapseCANN
    glm = DynamicLapseGLM(DEFAULT_GLM_FEATURES).fit(train_df)
    cann = DynamicLapseCANN.from_feature_spec(glm, spec, random_state=seed, device="cpu").fit(
        train_df, val_df=val_df
    )
    probs = cann.predict_proba(eval_df)
else:
    raise ValueError(f"Unknown model: {{model_name}}")

np.save({str(out_path)!r}, np.asarray(probs, dtype=np.float64))
"""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def _overall_ae_table(
    eval_df: pd.DataFrame,
    pred_cols: dict[str, str],
    target_col: str = "lapse_indicator",
    exposure_col: str = "exposure",
) -> pd.DataFrame:
    """Build a summary table of overall A/E metrics across candidate models."""
    rows: list[dict[str, object]] = []
    exposure_series = eval_df[exposure_col]
    actual_lapses = eval_df[target_col] * exposure_series

    for model_name, col in pred_cols.items():
        summary = compute_ae_summary(
            actual_lapses=actual_lapses,
            predicted_rate=eval_df[col],
            exposure=exposure_series,
        )
        rows.append(
            {
                "model": model_name,
                "total_exposure": summary.total_exposure,
                "actual_lapses": summary.actual_lapses,
                "expected_lapses": summary.expected_lapses,
                "actual_rate": summary.actual_lapse_rate,
                "expected_rate": summary.expected_lapse_rate,
                "ae_ratio": summary.ae_ratio,
                "ae_diff": summary.ae_diff,
            }
        )
    return pd.DataFrame(rows)


def _grouped_ae_table(
    eval_df: pd.DataFrame,
    group_col: str,
    pred_cols: dict[str, str],
    target_col: str = "lapse_indicator",
    exposure_col: str = "exposure",
) -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    for model_name, col in pred_cols.items():
        gdf = compute_grouped_ae(
            eval_df,
            group_col=group_col,
            pred_rate_col=col,
            actual_col=target_col,
            exposure_col=exposure_col,
        )
        sub = gdf[[group_col, "exposure", "actual_lapses", "expected_lapses", "ae_ratio"]].rename(
            columns={
                "expected_lapses": f"{model_name}_exp",
                "ae_ratio": f"{model_name}_ae",
            }
        )
        if merged is None:
            merged = sub
        else:
            drop_shared = [c for c in ["exposure", "actual_lapses"] if c in sub.columns]
            merged = merged.merge(sub.drop(columns=drop_shared), on=group_col, how="outer")
    assert merged is not None
    return merged


def main(group_cols: list[str], seed: int = 42) -> None:
    raw_df = generate_synthetic_panel().reset_index(drop=True)
    panel_df, _ = build_lapse_features(raw_df, include_spec=True)
    panel_df = panel_df.reset_index(drop=True)

    train_df, val_df, test_df = _split_panel(panel_df, seed=seed)
    eval_df = test_df if not test_df.empty else panel_df
    split_label = "test" if not test_df.empty else "full_panel"

    # Match row indices by position on the shared panel order
    train_idx = train_df.index.tolist()
    val_idx = val_df.index.tolist()
    eval_idx = eval_df.index.tolist()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        raw_path = tmp / "raw_panel.parquet"
        raw_df.to_parquet(raw_path, index=False)

        payload_path = tmp / "split_indices.json"
        payload_path.write_text(
            json.dumps(
                {
                    "raw_path": str(raw_path),
                    "train_idx": train_idx,
                    "val_idx": val_idx,
                    "eval_idx": eval_idx,
                }
            )
        )

        eval_scored = eval_df.copy()
        pred_cols: dict[str, str] = {}
        for model_name in ("glm", "lgbm", "cann"):
            out_path = tmp / f"pred_{model_name}.npy"
            _run_model_worker(model_name, payload_path, out_path, seed=seed)
            col_name = f"pred_{model_name}"
            eval_scored[col_name] = np.load(out_path)
            pred_cols[model_name] = col_name

    print(f"=== Overall A/E Comparison ({split_label} split, n={len(eval_scored):,}) ===")
    overall = _overall_ae_table(eval_scored, pred_cols)
    print(overall.round(4).to_string(index=False))

    for gcol in group_cols:
        if gcol not in eval_scored.columns:
            print(f"\n[Skipping group_col='{gcol}': column not found in DataFrame]")
            continue
        print(f"\n=== Grouped A/E Comparison by '{gcol}' ({split_label} split) ===")
        grouped = _grouped_ae_table(eval_scored, group_col=gcol, pred_cols=pred_cols)
        print(grouped.round(4).to_string(index=False))


if __name__ == "__main__":
    import os

    parser = argparse.ArgumentParser(
        description="Compare GLM, Monotonic LightGBM, and CANN A/E ratios."
    )
    parser.add_argument(
        "--group-cols",
        nargs="+",
        default=["itm_bucket", "duration_band"],
        help="Columns to compute grouped A/E ratios across.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split fallback.")
    args = parser.parse_args()
    main(group_cols=args.group_cols, seed=args.seed)