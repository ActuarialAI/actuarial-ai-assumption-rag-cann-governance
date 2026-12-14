"""Deterministic actuarial calculations for dynamic lapse analysis and governance."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


EPSILON = 1e-9


@dataclass(frozen=True)
class ActualToExpectedSummary:
    """Summary of exposure-weighted actual vs. expected lapse metrics."""

    total_exposure: float
    actual_lapses: float
    expected_lapses: float
    actual_lapse_rate: float
    expected_lapse_rate: float
    ae_ratio: float
    ae_diff: float


def safe_exposure_array(exposure: np.ndarray | pd.Series, floor: float = 1e-6) -> np.ndarray:
    """Return a non-negative, floored float64 exposure array."""
    if floor <= 0.0:
        raise ValueError("floor must be positive.")
    arr = np.asarray(exposure, dtype=np.float64)
    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
        raise ValueError("Exposure contains NaN or infinite values.")
    if np.any(arr < 0.0):
        raise ValueError("Exposure cannot contain negative values.")
    return np.clip(arr, floor, None)


def logit_to_prob(log_odds: np.ndarray | pd.Series | float) -> np.ndarray:
    """Numerically stable sigmoid mapping log-odds to probabilities in [0, 1]."""
    z = np.clip(np.asarray(log_odds, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def prob_to_logit(prob: np.ndarray | pd.Series | float, eps: float = 1e-6) -> np.ndarray:
    """Numerically stable inverse sigmoid mapping probabilities to log-odds."""
    p = np.clip(np.asarray(prob, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def expected_lapses_from_rate(
    predicted_rate: np.ndarray | pd.Series,
    exposure: np.ndarray | pd.Series,
) -> np.ndarray:
    """Compute expected lapse counts: E_i = q_hat_i * exposure_i."""
    rate = np.clip(np.asarray(predicted_rate, dtype=np.float64), 0.0, 1.0)
    exp = safe_exposure_array(exposure)
    if rate.shape != exp.shape:
        raise ValueError("predicted_rate and exposure must have matching shapes.")
    return rate * exp


def compute_ae_summary(
    actual_lapses: np.ndarray | pd.Series,
    predicted_rate: np.ndarray | pd.Series,
    exposure: np.ndarray | pd.Series,
) -> ActualToExpectedSummary:
    """Compute aggregate exposure-weighted A/E ratio and rate metrics."""
    actual = np.asarray(actual_lapses, dtype=np.float64)
    exp = safe_exposure_array(exposure)
    expected = expected_lapses_from_rate(predicted_rate, exp)

    if actual.shape != exp.shape:
        raise ValueError("actual_lapses and exposure must have matching shapes.")

    total_exp = float(np.sum(exp))
    tot_actual = float(np.sum(actual))
    tot_expected = float(np.sum(expected))

    actual_rate = tot_actual / max(total_exp, EPSILON)
    expected_rate = tot_expected / max(total_exp, EPSILON)
    ae_ratio = tot_actual / max(tot_expected, EPSILON)
    ae_diff = actual_rate - expected_rate

    return ActualToExpectedSummary(
        total_exposure=total_exp,
        actual_lapses=tot_actual,
        expected_lapses=tot_expected,
        actual_lapse_rate=actual_rate,
        expected_lapse_rate=expected_rate,
        ae_ratio=ae_ratio,
        ae_diff=ae_diff,
    )


def compute_grouped_ae(
    df: pd.DataFrame,
    group_col: str,
    actual_col: str = "lapse_indicator",
    pred_rate_col: str = "pred_lapse_prob",
    exposure_col: str = "exposure",
) -> pd.DataFrame:
    """Compute deterministic A/E diagnostics grouped by a slice dimension (e.g., itm_bucket)."""
    required = {group_col, actual_col, pred_rate_col, exposure_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for grouped A/E: {sorted(missing)}")

    work = df.copy()
    work["_exp"] = safe_exposure_array(work[exposure_col])
    work["_actual"] = work[actual_col].astype(np.float64)
    work["_expected"] = expected_lapses_from_rate(work[pred_rate_col], work["_exp"])

    grouped = (
        work.groupby(group_col, dropna=False, observed=False)[["_exp", "_actual", "_expected"]]
        .sum()
        .reset_index()
    )
    grouped["actual_lapse_rate"] = grouped["_actual"] / np.maximum(grouped["_exp"], EPSILON)
    grouped["expected_lapse_rate"] = grouped["_expected"] / np.maximum(grouped["_exp"], EPSILON)
    grouped["ae_ratio"] = grouped["_actual"] / np.maximum(grouped["_expected"], EPSILON)
    grouped = grouped.rename(
        columns={
            "_exp": "exposure",
            "_actual": "actual_lapses",
            "_expected": "expected_lapses",
        }
    )
    return grouped


def compute_itm_ratio(
    benefit_base: np.ndarray | pd.Series,
    account_value: np.ndarray | pd.Series,
    av_floor: float = 1.0,
) -> np.ndarray:
    """Compute guarantee moneyness (ITM ratio = Benefit Base / Account Value)."""
    bb = np.asarray(benefit_base, dtype=np.float64)
    av = np.maximum(np.asarray(account_value, dtype=np.float64), av_floor)
    if bb.shape != av.shape:
        raise ValueError("benefit_base and account_value must have matching shapes.")
    return bb / av