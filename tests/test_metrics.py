"""Unit tests for src/evaluation/metrics.py (written, not executed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    compute_timestamp_anomaly_flags,
    evaluate_by_subset,
    evaluate_classification,
    evaluate_regression,
    select_f1_threshold,
)


def test_evaluate_regression_exact_values() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.0, 3.0, 2.0, 4.0])

    result = evaluate_regression(y_true, y_pred)

    assert result["n_samples"] == pytest.approx(4.0)
    assert result["mae"] == pytest.approx(0.5)
    assert result["rmse"] == pytest.approx(np.sqrt(0.5))
    # SS_res = 2.0, SS_tot = 5.0 -> R2 = 1 - 2/5 = 0.6
    assert result["r2"] == pytest.approx(0.6)


def test_evaluate_classification_exact_counts_and_metrics() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.4, 0.35, 0.8])

    result = evaluate_classification(y_true, y_score, threshold=0.5)

    assert result["n_samples"] == 4
    assert result["n_positives"] == 2
    assert result["prevalence"] == pytest.approx(0.5)
    # Predictions at threshold 0.5: [0, 0, 0, 1] -> tn=2, fp=0, fn=1, tp=1
    assert result["tn"] == 2
    assert result["fp"] == 0
    assert result["fn"] == 1
    assert result["tp"] == 1
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(2.0 / 3.0)
    assert 0.0 <= result["roc_auc"] <= 1.0
    assert 0.0 <= result["pr_auc"] <= 1.0


def test_evaluate_classification_single_class_returns_nan_auc() -> None:
    y_true = np.array([0, 0, 0])
    y_score = np.array([0.1, 0.2, 0.3])

    result = evaluate_classification(y_true, y_score, threshold=0.5)

    assert np.isnan(result["roc_auc"])
    assert np.isnan(result["pr_auc"])
    assert result["prevalence"] == pytest.approx(0.0)


def test_select_f1_threshold_handles_constant_scores() -> None:
    y_true = np.array([0, 0, 1])
    y_score = np.array([0.2, 0.2, 0.2])

    thr, f1 = select_f1_threshold(y_true, y_score)

    assert thr == pytest.approx(0.5)
    assert f1 == pytest.approx(0.0)


def test_compute_timestamp_anomaly_flags_exact_definitions() -> None:
    orders = pd.DataFrame(
        {
            "order_id": ["clean", "cba", "dbc", "missing_app", "missing_car"],
            "order_approved_at": [
                "2018-01-01 10:00:00",
                "2018-01-03 10:00:00",
                "2018-01-01 10:00:00",
                None,
                "2018-01-01 10:00:00",
            ],
            "order_delivered_carrier_date": [
                "2018-01-02 10:00:00",
                "2018-01-02 10:00:00",
                "2018-01-05 10:00:00",
                "2018-01-02 10:00:00",
                None,
            ],
            "order_delivered_customer_date": [
                "2018-01-04 10:00:00",
                "2018-01-04 10:00:00",
                "2018-01-04 10:00:00",
                "2018-01-04 10:00:00",
                "2018-01-04 10:00:00",
            ],
        }
    )

    flags = compute_timestamp_anomaly_flags(orders).set_index("order_id")

    assert not flags.loc["clean", "has_timestamp_anomaly"]
    assert flags.loc["cba", "anomaly_carrier_before_approval"]
    assert flags.loc["cba", "has_timestamp_anomaly"]
    assert flags.loc["dbc", "anomaly_delivery_before_carrier"]
    assert flags.loc["dbc", "has_timestamp_anomaly"]
    assert flags.loc["missing_app", "missing_approval"]
    assert not flags.loc["missing_app", "has_timestamp_anomaly"]
    assert flags.loc["missing_car", "missing_carrier"]
    assert not flags.loc["missing_car", "has_timestamp_anomaly"]


def test_evaluate_by_subset_returns_all_clean_anomaly_rows() -> None:
    y_true = np.array([10.0, 20.0, 5.0])
    y_pred = np.array([11.0, 18.0, 6.0])
    mask = np.array([False, False, True])

    df = evaluate_by_subset(y_true, y_pred, mask, task="regression")

    assert list(df["subset"]) == ["all", "clean", "has_timestamp_anomaly"]
    assert list(df["n_samples"]) == [3.0, 2.0, 1.0]
