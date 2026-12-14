"""Domain-aligned feature engineering and monotonicity constraints for dynamic lapse."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


REQUIRED_BASE_COLUMNS = {
    "policy_id",
    "policy_duration",
    "attained_age",
    "account_value",
    "benefit_base",
    "surrender_charge_pct",
    "rate_spread",
    "withdrawal_flag",
    "distribution_channel",
    "exposure",
}

MODEL_FEATURE_COLUMNS = [
    "itm_ratio",
    "itm_excess",
    "itm_excess_clipped",
    "surrender_charge_pct",
    "in_surrender_period",
    "duration_8_cliff",
    "excess_rate_spread",
    "withdrawal_flag",
    "attained_age_centered",
    "channel_advisor",
    "channel_wirehouse",
    "channel_direct",
]

# Monotonicity directions for Monotonic LightGBM (+1 = non-decreasing lapse risk,
# -1 = non-increasing lapse risk, 0 = unconstrained).
MONOTONE_CONSTRAINTS: dict[str, int] = {
    "itm_ratio": -1,
    "itm_excess": -1,
    "itm_excess_clipped": -1,
    "surrender_charge_pct": -1,
    "in_surrender_period": -1,
    "duration_8_cliff": 1,
    "excess_rate_spread": 1,
    "withdrawal_flag": -1,
    "attained_age_centered": 1,
    "channel_advisor": 0,
    "channel_wirehouse": 0,
    "channel_direct": 0,
}


@dataclass(frozen=True)
class FeatureSpec:
    """Bundle of engineered feature names and constraint metadata."""

    feature_cols: list[str]
    monotone_constraints: list[int]


def build_lapse_features(
    df: pd.DataFrame,
    include_spec: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, FeatureSpec]:
    """Build clean actuarial and macroeconomic features for dynamic lapse modeling.

    Aligns feature definitions with Project 1 (`itm_excess`, `itm_excess_clipped`,
    `itm_bucket`, `in_surrender_period`, `duration_8_cliff`, `duration_band`,
    `excess_rate_spread`, `attained_age_centered`, `age_band`, `log_exposure`)
    while adding numeric indicator features and monotonicity constraints for Project 2.
    Does not mutate the input DataFrame in place.
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    missing = REQUIRED_BASE_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = df.copy()

    safe_av = np.maximum(out["account_value"].to_numpy(dtype=np.float64), 1.0)
    if "itm_ratio" in out.columns:
        itm_ratio = out["itm_ratio"].to_numpy(dtype=np.float64)
    else:
        itm_ratio = out["benefit_base"].to_numpy(dtype=np.float64) / safe_av

    duration = out["policy_duration"].to_numpy(dtype=np.int64)
    attained_age = out["attained_age"].to_numpy(dtype=np.float64)
    surrender_pct = out["surrender_charge_pct"].to_numpy(dtype=np.float64)
    rate_spread = out["rate_spread"].to_numpy(dtype=np.float64)
    withdrawal = out["withdrawal_flag"].to_numpy(dtype=np.float64)

    # Guarantee and moneyness features
    out["itm_ratio"] = np.round(itm_ratio, 4)
    out["itm_excess"] = out["itm_ratio"] - 1.0
    out["itm_excess_clipped"] = np.clip(out["itm_excess"], -0.25, 0.60)
    out["itm_bucket"] = pd.cut(
        out["itm_ratio"],
        bins=[-np.inf, 0.90, 1.00, 1.15, np.inf],
        labels=["out_of_the_money", "at_the_money", "mild_itm", "deep_itm"],
        right=False,
    ).astype(str)

    # Duration and surrender-charge cliff features
    out["in_surrender_period"] = (surrender_pct > 0.0).astype(np.int64)
    out["duration_8_cliff"] = (
        (duration == 8) & (out["itm_ratio"] < 1.15)
    ).astype(np.int64)
    out["duration_band"] = pd.cut(
        duration,
        bins=[0, 3, 7, 8, np.inf],
        labels=["dur_1_3", "dur_4_7_sc", "dur_8_cliff", "dur_9_plus"],
    ).astype(str)

    # Interest-rate disintermediation and age features
    out["excess_rate_spread"] = np.maximum(rate_spread - 0.005, 0.0)
    out["attained_age_centered"] = attained_age - 65.0
    out["age_band"] = pd.cut(
        attained_age,
        bins=[0, 54, 64, 74, np.inf],
        labels=["under_55", "age_55_64", "age_65_74", "age_75_plus"],
    ).astype(str)

    # Distribution channel indicators for numeric/tabular models
    channel = out["distribution_channel"].astype(str)
    out["withdrawal_flag"] = withdrawal.astype(np.int64)
    out["channel_advisor"] = (channel == "Advisor").astype(np.int64)
    out["channel_wirehouse"] = (channel == "Wirehouse").astype(np.int64)
    out["channel_direct"] = (channel == "Direct").astype(np.int64)

    # Safe exposure floor for log-offset modeling
    safe_exposure = np.clip(out["exposure"].to_numpy(dtype=np.float64), 1e-6, None)
    out["log_exposure"] = np.log(safe_exposure)

    if include_spec:
        spec = FeatureSpec(
            feature_cols=list(MODEL_FEATURE_COLUMNS),
            monotone_constraints=[MONOTONE_CONSTRAINTS[col] for col in MODEL_FEATURE_COLUMNS],
        )
        return out, spec

    return out

