"""Unit tests for src.features.estimated_delivery (NOT executed automatically)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.features.estimated_delivery import (
    audit_estimated_delivery_days,
    compute_estimated_delivery_days,
)


def test_compute_estimated_delivery_days_basic() -> None:
    orders = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3"],
            "order_purchase_timestamp": [
                "2018-01-01 00:00:00",
                "2018-01-01 12:00:00",
                "2018-01-05 00:00:00",
            ],
            "order_estimated_delivery_date": [
                "2018-01-11 00:00:00",
                "2018-01-03 00:00:00",
                "2018-01-05 00:00:00",
            ],
        }
    )

    result = compute_estimated_delivery_days(orders)

    assert result.index.name == "order_id"
    assert list(result.index) == ["o1", "o2", "o3"]
    assert list(result.columns) == ["estimated_delivery_days"]
    assert result.loc["o1", "estimated_delivery_days"] == pytest.approx(10.0)
    assert result.loc["o2", "estimated_delivery_days"] == pytest.approx(1.5)
    assert result.loc["o3", "estimated_delivery_days"] == pytest.approx(0.0)


def test_compute_estimated_delivery_days_missing_timestamp_is_nan() -> None:
    orders = pd.DataFrame(
        {
            "order_id": ["o1", "o2"],
            "order_purchase_timestamp": ["2018-01-01 00:00:00", None],
            "order_estimated_delivery_date": [None, "2018-01-10 00:00:00"],
        }
    )

    result = compute_estimated_delivery_days(orders)

    assert pd.isna(result.loc["o1", "estimated_delivery_days"])
    assert pd.isna(result.loc["o2", "estimated_delivery_days"])


def test_compute_estimated_delivery_days_validation_errors() -> None:
    missing_col = pd.DataFrame(
        {
            "order_id": ["o1"],
            "order_purchase_timestamp": ["2018-01-01 00:00:00"],
        }
    )
    with pytest.raises(ValueError, match="Missing required column"):
        compute_estimated_delivery_days(missing_col)

    dup_ids = pd.DataFrame(
        {
            "order_id": ["o1", "o1"],
            "order_purchase_timestamp": ["2018-01-01 00:00:00", "2018-01-02 00:00:00"],
            "order_estimated_delivery_date": ["2018-01-10 00:00:00", "2018-01-11 00:00:00"],
        }
    )
    with pytest.raises(ValueError, match="duplicate"):
        compute_estimated_delivery_days(dup_ids)


def test_audit_estimated_delivery_days_counts() -> None:
    orders = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4"],
            "order_purchase_timestamp": [
                "2018-01-01 00:00:00",
                "2018-01-02 00:00:00",
                "2018-01-03 00:00:00",
                None,
            ],
            "order_estimated_delivery_date": [
                "2018-01-05 00:00:00",
                "2018-01-02 00:00:00",
                "2018-01-01 00:00:00",
                "2018-01-10 00:00:00",
            ],
        }
    )

    est = compute_estimated_delivery_days(orders)
    audit = audit_estimated_delivery_days(est, reference_order_ids=["o1", "o2", "o99"])

    assert audit["n_rows"] == 4
    assert audit["n_nan"] == 1
    assert audit["n_negative"] == 1
    assert audit["n_zero"] == 1
    assert audit["n_reference_missing_in_est"] == 1
    assert audit["n_est_not_in_reference"] == 2
