"""Interpretable Generalized Linear Model (GLM) baseline for dynamic lapse."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.families.links import Logit

from src.actuarial.math_router import logit_to_prob, safe_exposure_array


DEFAULT_GLM_FEATURES: list[str] = [
    "itm_excess_clipped",
    "surrender_charge_pct",
    "in_surrender_period",
    "duration_8_cliff",
    "excess_rate_spread",
    "withdrawal_flag",
    "attained_age_centered",
    "channel_wirehouse",
    "channel_direct",
]


@dataclass
class DynamicLapseGLM:
    """Exposure-weighted logistic GLM for policy-year dynamic lapse rates."""

    feature_cols: list[str]
    model: object | None = None
    coefficients_: pd.Series | None = None

    def _build_design_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.feature_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required feature columns for GLM: {sorted(missing)}")
        x = df[self.feature_cols].astype(np.float64).copy()
        return sm.add_constant(x, has_constant="add")

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = "lapse_indicator",
        exposure_col: str = "exposure",
    ) -> "DynamicLapseGLM":
        """Fit an exposure-weighted binomial GLM with a logit link."""
        if df.empty:
            raise ValueError("Training DataFrame is empty.")
        if target_col not in df.columns:
            raise ValueError(f"Missing target column: '{target_col}'.")
        if exposure_col not in df.columns:
            raise ValueError(f"Missing exposure column: '{exposure_col}'.")

        y = np.clip(df[target_col].to_numpy(dtype=np.float64), 0.0, 1.0)
        exposure = safe_exposure_array(df[exposure_col])
        x_design = self._build_design_matrix(df)

        glm = sm.GLM(
            endog=y,
            exog=x_design,
            family=Binomial(link=Logit()),
            var_weights=exposure,
        )
        fitted = glm.fit()

        self.model = fitted
        self.coefficients_ = fitted.params.copy()
        return self

    def predict_log_odds(self, df: pd.DataFrame) -> np.ndarray:
        """Predict raw linear predictor (log-odds) for each policy-year row."""
        if self.model is None:
            raise RuntimeError("DynamicLapseGLM must be fitted before calling predict_log_odds.")
        x_design = self._build_design_matrix(df)
        preds = np.asarray(self.model.predict(x_design, which="linear"))
        return np.asarray(preds, dtype=np.float64)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict dynamic lapse probabilities in [0, 1]."""
        log_odds = self.predict_log_odds(df)
        return logit_to_prob(log_odds)

    def summary_table(self) -> pd.DataFrame:
        """Return parameter estimates, standard errors, z-stats, and p-values."""
        if self.model is None:
            raise RuntimeError("DynamicLapseGLM must be fitted before calling summary_table.")
        return pd.DataFrame(
            {
                "coef": self.model.params,
                "std_err": self.model.bse,
                "z_stat": self.model.tvalues,
                "p_value": self.model.pvalues,
            }
        )