"""Leakage-safe dataset splitting utilities for policy-year panels."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PanelSplit:
    """Container for train, validation, and test policy-year partitions."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def split_panel_by_policy(
    df: pd.DataFrame,
    group_col: str = "policy_id",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
    calendar_cutoff: int | None = None,
) -> PanelSplit:
    """Split a policy-year panel with zero policy overlap across partitions.

    When `calendar_cutoff` is provided, rows with `calendar_year < calendar_cutoff`
    are assigned to train/val (grouped by `group_col`), and rows with
    `calendar_year >= calendar_cutoff` are held out as an out-of-time test set—
    still ensuring no `group_col` appears in both train and val.
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty.")
    if group_col not in df.columns:
        raise ValueError(f"Missing required group column: '{group_col}'.")
    if not (0.0 < train_frac < 1.0) or not (0.0 <= val_frac < 1.0):
        raise ValueError("train_frac must be in (0, 1) and val_frac in [0, 1).")
    if train_frac + val_frac >= 1.0:
        raise ValueError("train_frac + val_frac must be strictly less than 1.0.")

    if calendar_cutoff is not None:
        if "calendar_year" not in df.columns:
            raise ValueError("Missing 'calendar_year' column required for calendar_cutoff.")

        pre_df = df[df["calendar_year"] < calendar_cutoff].copy()
        oot_df = df[df["calendar_year"] >= calendar_cutoff].copy()
        if pre_df.empty or oot_df.empty:
            raise ValueError(
                "calendar_cutoff produced an empty pre-cutoff or out-of-time partition."
            )

        rng = np.random.default_rng(seed)
        unique_groups = np.sort(pre_df[group_col].unique())
        shuffled = rng.permutation(unique_groups)

        rel_train_frac = train_frac / (train_frac + val_frac)
        n_train = max(1, int(len(shuffled) * rel_train_frac))
        train_ids = set(shuffled[:n_train])
        val_ids = set(shuffled[n_train:])

        train_df = pre_df[pre_df[group_col].isin(train_ids)].reset_index(drop=True)
        val_df = pre_df[pre_df[group_col].isin(val_ids)].reset_index(drop=True)
        test_df = oot_df.reset_index(drop=True)
        return PanelSplit(train=train_df, val=val_df, test=test_df)

    rng = np.random.default_rng(seed)
    unique_groups = np.sort(df[group_col].unique())
    shuffled = rng.permutation(unique_groups)

    n_total = len(shuffled)
    n_train = max(1, int(n_total * train_frac))
    n_val = int(n_total * val_frac)
    if n_train + n_val >= n_total:
        n_val = max(0, n_total - n_train - 1)

    train_ids = set(shuffled[:n_train])
    val_ids = set(shuffled[n_train : n_train + n_val])
    test_ids = set(shuffled[n_train + n_val :])

    train_df = df[df[group_col].isin(train_ids)].reset_index(drop=True)
    val_df = df[df[group_col].isin(val_ids)].reset_index(drop=True)
    test_df = df[df[group_col].isin(test_ids)].reset_index(drop=True)

    return PanelSplit(train=train_df, val=val_df, test=test_df)