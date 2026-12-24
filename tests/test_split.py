"""Unit tests for temporal train/validation/test splitting."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.split import temporal_split


def _make_synthetic_df() -> pd.DataFrame:
    """Create a small unsorted synthetic dataset with tied timestamps."""
    timestamps = [
        "2018-01-05 10:00:00",
        "2018-01-02 09:00:00",
        "2018-01-01 08:00:00",
        "2018-01-04 12:00:00",
        "2018-01-02 09:00:00",  # intentional tie with order_b
        "2018-01-03 15:00:00",
        "2018-01-06 18:00:00",
        "2018-01-07 20:00:00",
        "2018-01-08 07:00:00",
        "2018-01-09 22:00:00",
    ]
    order_ids = [
        "order_05",
        "order_02b",
        "order_01",
        "order_04",
        "order_02a",
        "order_03",
        "order_06",
        "order_07",
        "order_08",
        "order_09",
    ]
    return pd.DataFrame(
        {
            "order_id": order_ids,
            "order_purchase_timestamp": timestamps,
        }
    )


def test_no_overlap_and_complete_coverage() -> None:
    df = _make_synthetic_df()
    result = temporal_split(df, "order_purchase_timestamp", train_frac=0.70, val_frac=0.15)

    train_ids = set(result.loc[result["split"] == "train", "order_id"])
    val_ids = set(result.loc[result["split"] == "val", "order_id"])
    test_ids = set(result.loc[result["split"] == "test", "order_id"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert (train_ids | val_ids | test_ids) == set(df["order_id"])
    assert len(result) == len(df)


def test_temporal_order_preserved() -> None:
    df = _make_synthetic_df()
    result = temporal_split(df, "order_purchase_timestamp", train_frac=0.70, val_frac=0.15)

    merged = result.merge(df, on="order_id", how="left")
    merged["order_purchase_timestamp"] = pd.to_datetime(merged["order_purchase_timestamp"])

    max_train = merged.loc[merged["split"] == "train", "order_purchase_timestamp"].max()
    min_val = merged.loc[merged["split"] == "val", "order_purchase_timestamp"].min()
    max_val = merged.loc[merged["split"] == "val", "order_purchase_timestamp"].max()
    min_test = merged.loc[merged["split"] == "test", "order_purchase_timestamp"].min()

    assert max_train <= min_val
    assert max_val <= min_test


def test_deterministic_output() -> None:
    df = _make_synthetic_df()
    shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    run1 = temporal_split(df, "order_purchase_timestamp", train_frac=0.70, val_frac=0.15)
    run2 = temporal_split(shuffled, "order_purchase_timestamp", train_frac=0.70, val_frac=0.15)

    pd.testing.assert_frame_equal(run1, run2)


@pytest.mark.parametrize(
    "train_frac,val_frac",
    [
        (0.70, 0.30),
        (0.80, 0.25),
        (1.00, 0.10),
        (0.00, 0.20),
        (0.70, 0.00),
        (-0.10, 0.20),
    ],
)
def test_invalid_fractions_raise_value_error(train_frac: float, val_frac: float) -> None:
    df = _make_synthetic_df()
    with pytest.raises(ValueError):
        temporal_split(df, "order_purchase_timestamp", train_frac=train_frac, val_frac=val_frac)
