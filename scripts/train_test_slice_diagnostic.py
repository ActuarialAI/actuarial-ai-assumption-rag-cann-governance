"""Check actual lapse rates across train, val, and test splits by slice."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.compare_models_ae import _split_panel
from src.data.synthetic_panel import generate_synthetic_panel
from src.features.lapse_features import build_lapse_features


def main() -> None:
    raw_df = generate_synthetic_panel().reset_index(drop=True)
    panel_df, _ = build_lapse_features(raw_df, include_spec=True)
    panel_df = panel_df.reset_index(drop=True)

    train_df, val_df, test_df = _split_panel(panel_df)

    for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
        total_exp = float(d["exposure"].sum())
        lapses = float((d["lapse_indicator"] * d["exposure"]).sum())
        overall_rate = lapses / total_exp if total_exp > 0 else 0.0
        print(f"=== {name} (n={len(d):,}, overall_rate={overall_rate:.4f}) ===")

        for col in ["itm_bucket", "duration_band"]:
            if col not in d.columns:
                continue
            grouped = (
                d.assign(_weighted_lapses=d["lapse_indicator"] * d["exposure"])
                .groupby(col, observed=False)
                .agg(
                    exposure=("exposure", "sum"),
                    actual_lapses=("_weighted_lapses", "sum"),
                )
            )
            grouped["actual_rate"] = grouped["actual_lapses"] / grouped["exposure"]
            print(grouped.round(4).to_string())
            print()


if __name__ == "__main__":
    main()