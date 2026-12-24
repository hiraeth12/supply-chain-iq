"""Unit tests for src/models/preprocessing.py (written, not executed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.preprocessing import build_preprocessor, infer_feature_columns


def test_infer_feature_columns_respects_dtypes_and_exclusions() -> None:
    df = pd.DataFrame(
        {
            "order_id": ["a", "b"],
            "is_late": [0, 1],
            "weight_g": [100.0, 200.0],
            "total_items": [1, 2],
            "customer_state": ["SP", "RJ"],
            "primary_product_category": ["pet_shop", "cool_stuff"],
        }
    )

    num_cols, cat_cols = infer_feature_columns(df, exclude_cols=["order_id", "is_late"])

    assert num_cols == ["weight_g", "total_items"]
    assert cat_cols == ["customer_state", "primary_product_category"]


def test_infer_feature_columns_raises_when_empty() -> None:
    df = pd.DataFrame({"order_id": ["a", "b"]})
    with pytest.raises(ValueError, match="No feature columns remain"):
        infer_feature_columns(df, exclude_cols=["order_id"])


def test_preprocessor_fits_median_on_train_only_no_leakage() -> None:
    train_df = pd.DataFrame(
        {
            "num_a": [10.0, 20.0, 30.0, np.nan],
            "cat_a": ["SP", "RJ", None, "SP"],
        }
    )
    # Extreme values in val must NOT influence the imputer median learned on train.
    val_df = pd.DataFrame(
        {
            "num_a": [np.nan, 1_000_000.0],
            "cat_a": ["UNSEEN_STATE", None],
        }
    )

    preprocessor = build_preprocessor(
        numeric_cols=["num_a"],
        categorical_cols=["cat_a"],
        scale_numeric=False,
    )
    X_train = preprocessor.fit_transform(train_df)
    X_val = preprocessor.transform(val_df)

    # Train median of [10, 20, 30] is 20.0
    assert X_train[3, 0] == pytest.approx(20.0)
    assert X_val[0, 0] == pytest.approx(20.0)
    assert X_val[1, 0] == pytest.approx(1_000_000.0)

    # Unseen category produces all-zero one-hot row (does not raise)
    assert np.all(X_val[0, 1:] == 0.0)

    # Missing category in val maps to the learned "unknown" column
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    categories = list(cat_encoder.categories_[0])
    assert "unknown" in categories
    unknown_idx = 1 + categories.index("unknown")
    assert X_val[1, unknown_idx] == pytest.approx(1.0)


def test_preprocessor_scales_numeric_using_train_stats_only() -> None:
    train_df = pd.DataFrame({"num_a": [0.0, 2.0, 4.0]})
    val_df = pd.DataFrame({"num_a": [100.0]})

    preprocessor = build_preprocessor(
        numeric_cols=["num_a"],
        categorical_cols=[],
        scale_numeric=True,
    )
    X_train = preprocessor.fit_transform(train_df)
    X_val = preprocessor.transform(val_df)

    # Train mean = 2.0, std = sqrt(8/3)
    expected_std = np.sqrt(8.0 / 3.0)
    assert np.mean(X_train[:, 0]) == pytest.approx(0.0, abs=1e-12)
    assert X_val[0, 0] == pytest.approx((100.0 - 2.0) / expected_std)


def test_build_preprocessor_rejects_overlapping_columns() -> None:
    with pytest.raises(ValueError, match="both numeric and categorical"):
        build_preprocessor(numeric_cols=["x"], categorical_cols=["x"])
