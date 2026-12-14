"""Monotonic LightGBM model for exposure-weighted dynamic lapse modeling."""

from __future__ import annotations

from dataclasses import dataclass
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.actuarial.math_router import logit_to_prob, prob_to_logit, safe_exposure_array
from src.features.lapse_features import FeatureSpec, MODEL_FEATURE_COLUMNS, MONOTONE_CONSTRAINTS


@dataclass
class MonotonicLapseLGBM:
    """Exposure-weighted binary LightGBM classifier with actuarial monotonicity constraints."""

    feature_cols: list[str]
    monotone_constraints: list[int]
    params: dict[str, object] | None = None
    model: lgb.LGBMClassifier | None = None

    @classmethod
    def from_feature_spec(
        cls,
        spec: FeatureSpec,
        params: dict[str, object] | None = None,
    ) -> "MonotonicLapseLGBM":
        """Instantiate directly from a FeatureSpec produced by build_lapse_features."""
        return cls(
            feature_cols=list(spec.feature_cols),
            monotone_constraints=list(spec.monotone_constraints),
            params=params,
        )

    @classmethod
    def default_config(cls) -> "MonotonicLapseLGBM":
        """Instantiate using default MODEL_FEATURE_COLUMNS and MONOTONE_CONSTRAINTS."""
        cols = list(MODEL_FEATURE_COLUMNS)
        constraints = [MONOTONE_CONSTRAINTS[c] for c in cols]
        return cls(feature_cols=cols, monotone_constraints=constraints)

    def _default_params(self) -> dict[str, object]:
        return {
            "objective": "binary",
            "n_estimators": 300,
            "learning_rate": 0.03,
            "num_leaves": 15,
            "min_child_samples": 100,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "monotone_constraints": self.monotone_constraints,
            "monotone_constraints_method": "advanced",
            "random_state": 42,
            "n_jobs": 1,
            "verbose": -1,
        }

    def _extract_X(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.feature_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required feature columns for LightGBM: {sorted(missing)}")
        return df[self.feature_cols].astype(np.float64).copy()

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = "lapse_indicator",
        exposure_col: str = "exposure",
        val_df: pd.DataFrame | None = None,
    ) -> "MonotonicLapseLGBM":
        """Fit exposure-weighted monotonic LightGBM with optional early stopping on val_df."""
        if df.empty:
            raise ValueError("Training DataFrame is empty.")
        if target_col not in df.columns:
            raise ValueError(f"Missing target column: '{target_col}'.")
        if exposure_col not in df.columns:
            raise ValueError(f"Missing exposure column: '{exposure_col}'.")
        if len(self.monotone_constraints) != len(self.feature_cols):
            raise ValueError("monotone_constraints length must match feature_cols length.")

        x_train = self._extract_X(df)
        y_train = np.clip(df[target_col].to_numpy(dtype=np.float64), 0.0, 1.0).astype(int)
        w_train = safe_exposure_array(df[exposure_col])

        merged_params = self._default_params()
        if self.params:
            merged_params.update(self.params)
        merged_params["monotone_constraints"] = list(self.monotone_constraints)

        clf = lgb.LGBMClassifier(**merged_params)

        fit_kwargs: dict[str, object] = {"sample_weight": w_train}
        if val_df is not None and not val_df.empty:
            x_val = self._extract_X(val_df)
            y_val = np.clip(val_df[target_col].to_numpy(dtype=np.float64), 0.0, 1.0).astype(int)
            w_val = safe_exposure_array(val_df[exposure_col])
            fit_kwargs["eval_set"] = [(x_val, y_val)]
            fit_kwargs["eval_sample_weight"] = [w_val]
            fit_kwargs["callbacks"] = [lgb.early_stopping(stopping_rounds=30, verbose=False)]

        clf.fit(x_train, y_train, **fit_kwargs)
        self.model = clf
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict dynamic lapse probabilities in [0, 1]."""
        if self.model is None:
            raise RuntimeError("MonotonicLapseLGBM must be fitted before calling predict_proba.")
        x_df = self._extract_X(df)
        probs = self.model.predict_proba(x_df)[:, 1]
        return np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    def predict_log_odds(self, df: pd.DataFrame) -> np.ndarray:
        """Predict log-odds corresponding to predicted lapse probabilities."""
        return prob_to_logit(self.predict_proba(df))

    def feature_importances(self, importance_type: str = "gain") -> pd.Series:
        """Return feature importances indexed by feature column name."""
        if self.model is None:
            raise RuntimeError(
                "MonotonicLapseLGBM must be fitted before calling feature_importances."
            )
        booster = self.model.booster_
        values = booster.feature_importance(importance_type=importance_type)
        return pd.Series(values, index=self.feature_cols, name=importance_type).sort_values(
            ascending=False
        )