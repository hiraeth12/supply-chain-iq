"""Deterministic temporal train/validation/test split utilities."""

from __future__ import annotations

import pandas as pd


def temporal_split(
    df: pd.DataFrame,
    time_col: str,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> pd.DataFrame:
    """Assign each row to ``train``, ``val``, or ``test`` in chronological order.

    Rows are sorted deterministically by ``(time_col, order_id)`` ascending and
    sliced sequentially into contiguous partitions so future orders do not leak
    into earlier splits.

    Parameters
    ----------
    df:
        Input DataFrame containing at least ``order_id`` and ``time_col``.
    time_col:
        Name of the timestamp column used to order observations chronologically.
    train_frac:
        Fraction of rows assigned to ``train``. Must satisfy ``train_frac > 0``.
    val_frac:
        Fraction of rows assigned to ``val``. Must satisfy ``val_frac > 0`` and
        ``train_frac + val_frac < 1.0``.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``["order_id", "split"]`` sorted by
        ``(time_col, order_id)`` ascending.

    Raises
    ------
    ValueError
        If split fractions are invalid, required columns are missing, ``df`` is
        empty, ``order_id`` contains nulls or duplicates, or ``time_col``
        contains missing/unparseable timestamps.
    """
    if train_frac <= 0.0 or val_frac <= 0.0 or (train_frac + val_frac) >= 1.0:
        raise ValueError(
            "Invalid split fractions: require train_frac > 0, val_frac > 0, "
            f"and train_frac + val_frac < 1.0 (got train_frac={train_frac}, "
            f"val_frac={val_frac})."
        )

    required_cols = {"order_id", time_col}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required column(s): {sorted(missing_cols)}")

    if len(df) == 0:
        raise ValueError("Input DataFrame is empty.")

    if df["order_id"].isna().any():
        raise ValueError("Column 'order_id' contains missing values.")

    if df["order_id"].duplicated().any():
        raise ValueError("Column 'order_id' contains duplicate values.")

    sorted_df = df[["order_id", time_col]].copy()
    sorted_df[time_col] = pd.to_datetime(sorted_df[time_col], errors="coerce")

    if sorted_df[time_col].isna().any():
        n_missing = int(sorted_df[time_col].isna().sum())
        raise ValueError(
            f"Column '{time_col}' contains {n_missing} missing or unparseable timestamp(s)."
        )

    sorted_df = sorted_df.sort_values(
        by=[time_col, "order_id"],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    n = len(sorted_df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    if train_end == 0 or val_end <= train_end or val_end >= n:
        raise ValueError(
            f"Dataset size n={n} is too small for non-empty splits with "
            f"train_frac={train_frac}, val_frac={val_frac}."
        )

    split_labels = pd.Series("test", index=sorted_df.index)
    split_labels.iloc[:train_end] = "train"
    split_labels.iloc[train_end:val_end] = "val"

    return pd.DataFrame(
        {
            "order_id": sorted_df["order_id"],
            "split": split_labels,
        }
    )
