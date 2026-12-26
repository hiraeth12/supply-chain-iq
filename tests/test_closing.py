"""Unit tests for closing-experiment helpers and LightGBM presets (not executed here)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.temporal_cv import build_expanding_window_folds
from src.evaluation.closing import (
    assert_no_test_ids,
    compute_gap_deltas,
    compute_topk_metrics,
    compute_win_counts_with_preset,
    select_oof_threshold_and_evaluate,
)
from src.models.baselines import build_classification_models, build_regression_models
from src.models.lgbm_presets import LGBM_PRESETS, LGBM_SUBSAMPLE_PARAMS, get_lgbm_preset_params


def test_oof_threshold_uses_only_folds_1_to_3() -> None:
    oof_rows = [
        {"order_id": f"f1_{i}", "fold": 1, "y_true": int(i >= 3), "y_score": s}
        for i, s in enumerate([0.1, 0.2, 0.3, 0.7, 0.8])
    ] + [
        {"order_id": f"f2_{i}", "fold": 2, "y_true": int(i >= 3), "y_score": s}
        for i, s in enumerate([0.05, 0.25, 0.35, 0.75, 0.9])
    ] + [
        {"order_id": f"f3_{i}", "fold": 3, "y_true": int(i >= 3), "y_score": s}
        for i, s in enumerate([0.15, 0.2, 0.4, 0.65, 0.85])
    ]
    eval_a = pd.DataFrame(
        [
            {"order_id": "f4_0", "fold": 4, "y_true": 0, "y_score": 0.99},
            {"order_id": "f4_1", "fold": 4, "y_true": 1, "y_score": 0.01},
        ]
    )
    eval_b = pd.DataFrame(
        [
            {"order_id": "f4_0", "fold": 4, "y_true": 1, "y_score": 0.05},
            {"order_id": "f4_1", "fold": 4, "y_true": 0, "y_score": 0.95},
        ]
    )
    oof_df = pd.DataFrame(oof_rows)

    res_a = select_oof_threshold_and_evaluate(oof_df, eval_a, oof_folds=(1, 2, 3), eval_fold=4)
    res_b = select_oof_threshold_and_evaluate(oof_df, eval_b, oof_folds=(1, 2, 3), eval_fold=4)

    assert res_a["threshold_oof"] == pytest.approx(res_b["threshold_oof"])
    assert res_a["oof_f1"] == pytest.approx(res_b["oof_f1"])
    assert res_a["n_oof_pool"] == 15

    # Fold 4 inside oof_folds must fail
    with pytest.raises(ValueError, match="eval_fold"):
        select_oof_threshold_and_evaluate(oof_df, eval_a, oof_folds=(1, 2, 3, 4), eval_fold=4)

    # Overlapping order_id between OOF pool and eval fold must fail
    eval_overlap = eval_a.copy()
    eval_overlap.loc[0, "order_id"] = "f1_0"
    with pytest.raises(ValueError, match="overlap"):
        select_oof_threshold_and_evaluate(oof_df, eval_overlap, oof_folds=(1, 2, 3), eval_fold=4)


def test_topk_ranking_and_ties() -> None:
    # Distinct scores: top 20% of 5 = 1 row -> index 3 (score 0.9, label 1)
    y_true = np.array([0, 0, 1, 1, 0])
    y_score = np.array([0.1, 0.2, 0.5, 0.9, 0.3])
    res = compute_topk_metrics(y_true, y_score, k_frac=0.2)
    assert res["n_top_k"] == 1.0
    assert res["flagged_frac"] == pytest.approx(0.2)
    assert res["precision_at_k"] == pytest.approx(1.0)
    assert res["recall_at_k"] == pytest.approx(0.5)
    assert res["lift_at_k"] == pytest.approx(2.5)

    # Tied scores: mergesort preserves input order among ties (selects indices 0 and 1)
    y_true_tie = np.array([1, 0, 1, 0])
    y_score_tie = np.array([0.5, 0.5, 0.5, 0.5])
    res_tie = compute_topk_metrics(y_true_tie, y_score_tie, k_frac=0.5)
    assert res_tie["n_top_k"] == 2.0
    assert res_tie["n_positives_in_top_k"] == 1.0
    assert res_tie["precision_at_k"] == pytest.approx(0.5)
    assert res_tie["recall_at_k"] == pytest.approx(0.5)


def test_compute_gap_deltas() -> None:
    df = pd.DataFrame(
        [
            {"gap_days": 0, "fold": 1, "model": "lightgbm_L1", "variant": "H0", "mae": 4.0},
            {"gap_days": 30, "fold": 1, "model": "lightgbm_L1", "variant": "H0", "mae": 4.5},
            {"gap_days": 0, "fold": 2, "model": "lightgbm_L1", "variant": "H0", "mae": 6.0},
            {"gap_days": 30, "fold": 2, "model": "lightgbm_L1", "variant": "H0", "mae": 5.8},
        ]
    )
    per_fold, summary = compute_gap_deltas(
        df,
        metric_cols=["mae"],
        group_cols=["model", "variant"],
        base_gap=0,
        target_gap=30,
    )
    assert per_fold["mae_delta"].tolist() == pytest.approx([0.5, -0.2])
    assert summary["mae_delta_mean"].iloc[0] == pytest.approx(0.15)
    assert summary["mae_delta_min"].iloc[0] == pytest.approx(-0.2)
    assert summary["mae_delta_max"].iloc[0] == pytest.approx(0.5)
    assert summary["mae_delta_range"].iloc[0] == pytest.approx(0.7)


def test_p_default_matches_baseline_nb10() -> None:
    p_def = get_lgbm_preset_params("P_DEFAULT")
    assert p_def == LGBM_PRESETS["P_DEFAULT"]
    assert p_def["n_estimators"] == 300
    assert p_def["learning_rate"] == 0.05
    assert p_def["num_leaves"] == 31
    assert "min_child_samples" not in p_def
    for k, v in LGBM_SUBSAMPLE_PARAMS.items():
        assert p_def[k] == v

    reg_ref = build_regression_models(
        ["x"], [], random_state=42, lgbm_extra_params={**LGBM_SUBSAMPLE_PARAMS, "objective": "regression_l1"}
    )["lightgbm"].named_steps["model"].get_params()
    reg_pre = build_regression_models(
        ["x"], [], random_state=42, lgbm_extra_params={**p_def, "objective": "regression_l1"}
    )["lightgbm"].named_steps["model"].get_params()
    assert reg_pre == reg_ref

    clf_ref = build_classification_models(
        ["x"], [], random_state=42, lgbm_extra_params=LGBM_SUBSAMPLE_PARAMS
    )["lightgbm"].named_steps["model"].get_params()
    clf_pre = build_classification_models(
        ["x"], [], random_state=42, lgbm_extra_params=p_def
    )["lightgbm"].named_steps["model"].get_params()
    assert clf_pre == clf_ref

    assert LGBM_PRESETS["P_MODERATE"]["num_leaves"] == 15
    assert LGBM_PRESETS["P_MODERATE"]["min_child_samples"] == 100
    assert LGBM_PRESETS["P_STRONG"]["num_leaves"] == 7
    assert LGBM_PRESETS["P_STRONG"]["min_child_samples"] == 300


def test_expanding_window_gap_respects_order_and_embargo() -> None:
    dates = pd.date_range("2018-01-01", periods=200, freq="D")
    df = pd.DataFrame({"order_id": [f"o{i}" for i in range(200)], "order_purchase_timestamp": dates})
    folds = build_expanding_window_folds(df, n_folds=3, gap_days=30)
    assert len(folds) == 3
    for fi in folds:
        tr_ids = set(fi["train_order_ids"])
        va_ids = set(fi["val_order_ids"])
        assert tr_ids.isdisjoint(va_ids)
        assert fi["train_max_time"] <= fi["val_min_time"] - pd.Timedelta(days=30)


def test_rejects_test_order_ids() -> None:
    with pytest.raises(ValueError, match="Test set leakage"):
        assert_no_test_ids(["a", "b", "test_1"], {"test_1"}, context="unit_test")

    with pytest.raises(ValueError, match="Test set leakage"):
        compute_topk_metrics(
            np.array([0, 1]),
            np.array([0.2, 0.8]),
            k_frac=0.5,
            order_ids=["a", "test_1"],
            test_order_ids={"test_1"},
        )

    oof_df = pd.DataFrame([{"order_id": "test_1", "fold": 1, "y_true": 1, "y_score": 0.9}])
    eval_df = pd.DataFrame([{"order_id": "v_1", "fold": 4, "y_true": 0, "y_score": 0.1}])
    with pytest.raises(ValueError, match="Test set leakage"):
        select_oof_threshold_and_evaluate(
            oof_df, eval_df, oof_folds=(1,), eval_fold=4, test_order_ids={"test_1"}
        )

    dates = pd.date_range("2018-01-01", periods=10, freq="D")
    cv_df = pd.DataFrame({"order_id": [f"o{i}" for i in range(10)], "order_purchase_timestamp": dates})
    with pytest.raises(ValueError, match="Test set leakage"):
        build_expanding_window_folds(cv_df, n_folds=2, test_order_ids={"o9"})


def test_win_counts_with_preset_columns() -> None:
    df = pd.DataFrame(
        [
            {"model": "lightgbm_L1", "variant": "H0", "preset": "P_DEFAULT", "fold": 1, "mae": 4.0},
            {"model": "lightgbm_L1", "variant": "H0", "preset": "P_DEFAULT", "fold": 2, "mae": 6.0},
            {"model": "lightgbm_L1", "variant": "H0", "preset": "P_MODERATE", "fold": 1, "mae": 3.8},
            {"model": "lightgbm_L1", "variant": "H0", "preset": "P_MODERATE", "fold": 2, "mae": 6.1},
        ]
    )
    out = compute_win_counts_with_preset(
        df,
        baseline_model="lightgbm_L1",
        baseline_variant="H0",
        baseline_preset="P_DEFAULT",
        metric_col="mae",
        higher_is_better=False,
    )
    assert len(out) == 1
    row = out.iloc[0]
    assert row["preset"] == "P_MODERATE"
    assert row["wins"] == 1
    assert row["losses"] == 1
    assert row["ties"] == 0
    assert row["mean_delta"] == pytest.approx(-0.05)
