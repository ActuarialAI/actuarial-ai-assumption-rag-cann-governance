"""Inspect feature specs and slice-level predicted rates for GLM, LGBM, and CANN."""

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

from src.data.synthetic_panel import generate_synthetic_panel
from src.features.lapse_features import build_lapse_features
from src.models.glm_model import DEFAULT_GLM_FEATURES, DynamicLapseGLM


def _fit_and_predict_in_subprocess(
    model_name: str,
    panel_path: Path,
    out_npy: Path,
    seed: int = 42,
) -> np.ndarray:
    """Fit and score a single model in a separate process to avoid OpenMP collisions."""
    code = f"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path({str(ROOT)!r})
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.lapse_features import build_lapse_features
from src.models.glm_model import DEFAULT_GLM_FEATURES, DynamicLapseGLM

raw_df = pd.read_parquet({str(panel_path)!r})
panel_df, spec = build_lapse_features(raw_df, include_spec=True)

model_name = {model_name!r}
seed = int({seed})

if model_name == "lgbm":
    from src.models.lgbm_model import MonotonicLapseLGBM

    lgbm = MonotonicLapseLGBM.from_feature_spec(spec).fit(panel_df)
    probs = lgbm.predict_proba(panel_df)
elif model_name == "cann":
    import torch
    torch.set_num_threads(1)
    from src.models.cann_model import DynamicLapseCANN

    glm = DynamicLapseGLM(DEFAULT_GLM_FEATURES).fit(panel_df)
    cann = DynamicLapseCANN.from_feature_spec(
        glm,
        spec,
        random_state=seed,
        device="cpu",
    ).fit(panel_df)
    probs = cann.predict_proba(panel_df)
else:
    raise ValueError(f"Unsupported model: {{model_name}}")

np.save({str(out_npy)!r}, np.asarray(probs, dtype=np.float64))
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    return np.load(out_npy)


def main(seed: int = 42) -> None:
    raw_df = generate_synthetic_panel().reset_index(drop=True)
    panel_df, spec = build_lapse_features(raw_df, include_spec=True)
    panel_df = panel_df.reset_index(drop=True)

    print("All panel columns:", list(panel_df.columns))
    print("DEFAULT_GLM_FEATURES:", DEFAULT_GLM_FEATURES)
    print("spec.feature_cols:", getattr(spec, "feature_cols", None))
    print(
        "monotone_constraints:",
        getattr(spec, "monotone_constraints", getattr(spec, "monotonic_cst", None)),
    )

    # 1. GLM in-process
    glm = DynamicLapseGLM(DEFAULT_GLM_FEATURES).fit(panel_df)
    panel_df["pred_glm"] = glm.predict_proba(panel_df)

    # 2. LightGBM and CANN in isolated subprocesses
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        raw_path = tmp / "raw_panel.parquet"
        raw_df.to_parquet(raw_path, index=False)

        panel_df["pred_lgbm"] = _fit_and_predict_in_subprocess(
            "lgbm", raw_path, tmp / "pred_lgbm.npy", seed=seed
        )
        panel_df["pred_cann"] = _fit_and_predict_in_subprocess(
            "cann", raw_path, tmp / "pred_cann.npy", seed=seed
        )

    for col in ["itm_bucket", "duration_band"]:
        print(f"\nMean actual vs. predicted lapse rate by {col}:")
        summary = panel_df.groupby(col, observed=False)[
            ["lapse_indicator", "pred_glm", "pred_lgbm", "pred_cann"]
        ].mean()
        print(summary.round(4).to_string())


if __name__ == "__main__":
    main()