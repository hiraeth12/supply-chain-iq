"""Unit tests for src.data.temporal_cv and src.evaluation.ablation (NOT executed automatically)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.temporal_cv import build_expanding_window_folds
from src.evaluation.ablation import build_feature_variants, summarize_metric_table


def _make_sample_df(n: int = 20) -> pd.DataFrame:
    timestamps = pd.date_range("2018-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "order_id": [f"ord_{i:03d}" for i in range(n)],
            "order_purchase_timestamp": timestamps,
        }
    )


def test_expanding_window_folds_chronology_and_disjoint() -> None:
    df = _make_sample_df(20)
    folds = build_expanding_window_folds(
        df,
        time_col="order_purchase_timestamp",
        n_folds=4,
    )

    assert len(folds) == 4
    val_sizes = [f["n_val"] for f in folds]
    assert len(set(val_sizes)) == 1
    assert val_sizes[0] == 4

    train_sizes = [f["n_train"] for f in folds]
    assert train_sizes == [4, 8, 12, 16]

    for fold in folds:
        train_ids = set(fold["train_order_ids"])
        val_ids = set(fold["val_order_ids"])
        assert train_ids.isdisjoint(val_ids)
        assert fold["train_max_time"] <= fold["val_min_time"]


def test_expanding_window_folds_deterministic_when_shuffled() -> None:
    df = _make_sample_df(25)
    df_shuffled = df.sample(frac=1.0, random_state=123).reset_index(drop=True)

    folds_a = build_expanding_window_folds(df, n_folds=4)
    folds_b = build_expanding_window_folds(df_shuffled, n_folds=4)

    for fa, fb in zip(folds_a, folds_b):
        assert fa["train_order_ids"] == fb["train_order_ids"]
        assert fa["val_order_ids"] == fb["val_order_ids"]


def test_expanding_window_folds_rejects_test_leakage() -> None:
    df = _make_sample_df(15)
    with pytest.raises(ValueError, match="Test set leakage"):
        build_expanding_window_folds(
            df,
            n_folds=3,
            test_order_ids={"ord_014"},
        )


def test_expanding_window_folds_invalid_inputs() -> None:
    df = _make_sample_df(10)
    with pytest.raises(ValueError, match="n_folds"):
        build_expanding_window_folds(df, n_folds=1)

    with pytest.raises(ValueError, match="empty"):
        build_expanding_window_folds(df.iloc[0:0], n_folds=2)

    with pytest.raises(ValueError, match="Missing required column"):
        build_expanding_window_folds(df.drop(columns=["order_purchase_timestamp"]), n_folds=2)


def test_build_feature_variants() -> None:
    base = [
        "purchase_hour",
        "purchase_dayofweek",
        "purchase_day",
        "purchase_month",
        "purchase_year",
        "is_weekend",
        "total_items",
    ]
    variants = build_feature_variants(base, extra_col="estimated_delivery_days")

    assert list(variants.keys()) == ["V0", "V1", "V2", "V3", "V4"]
    assert variants["V0"] == base
    assert "purchase_year" not in variants["V1"]
    assert "purchase_month" in variants["V1"]
    assert set(["purchase_year", "purchase_month", "purchase_day"]).isdisjoint(variants["V2"])
    assert set(["purchase_hour", "purchase_dayofweek", "is_weekend"]).issubset(variants["V2"])
    assert variants["V3"] == [*base, "estimated_delivery_days"]
    assert variants["V4"] == [*variants["V2"], "estimated_delivery_days"]


def test_summarize_metric_table() -> None:
    df = pd.DataFrame(
        {
            "variant": ["V0", "V0", "V1"],
            "model": ["lightgbm", "lightgbm", "lightgbm"],
            "mae": [4.0, 5.0, 4.5],
        }
    )
    out = summarize_metric_table(df, group_cols=["variant", "model"], metric_cols=["mae"])

    row_v0 = out[out["variant"] == "V0"].iloc[0]
    assert row_v0["n_runs"] == 2
    assert row_v0["mae_mean"] == pytest.approx(4.5)
    assert row_v0["mae_min"] == pytest.approx(4.0)
    assert row_v0["mae_max"] == pytest.approx(5.0)
    assert row_v0["mae_range"] == pytest.approx(1.0)
