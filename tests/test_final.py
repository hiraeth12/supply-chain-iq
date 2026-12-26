"""Unit tests for final training, gap cutoff, lock guard, hash check, and model card."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.temporal_cv import build_expanding_window_folds
from src.evaluation.closing import compute_topk_metrics
from src.evaluation.final_eval import (
    evaluate_final_test_task_b,
    generate_model_card_markdown,
    guard_single_test_eval,
    verify_model_hashes,
    write_eval_lock,
)
from src.models.final import assert_no_test_targets_loaded, compute_file_sha256, select_final_train_rows


def test_final_train_rows_respect_cutoff_and_exclude_test() -> None:
    dates = pd.date_range("2018-01-01", periods=100, freq="D")
    splits = ["train"] * 60 + ["val"] * 20 + ["test"] * 20
    df = pd.DataFrame(
        {
            "order_id": [f"o{i}" for i in range(100)],
            "order_purchase_timestamp": dates,
            "split": splits,
        }
    )
    info = select_final_train_rows(df, gap_days=30)
    assert info["test_start"] == pd.Timestamp("2018-03-22")
    assert info["train_cutoff"] == pd.Timestamp("2018-02-20")
    assert info["train_max_time"] <= info["train_cutoff"]
    assert set(info["train_order_ids"]).isdisjoint(set(info["test_order_ids"]))
    assert info["n_train_final"] == 51
    assert info["n_dropped_gap"] == 29
    assert info["n_test"] == 20


def test_gap_rule_matches_temporal_cv() -> None:
    dates = pd.date_range("2018-01-01", periods=150, freq="D")
    df = pd.DataFrame(
        {
            "order_id": [f"o{i}" for i in range(150)],
            "order_purchase_timestamp": dates,
        }
    )
    # Emulate last fold of temporal_cv (val = last 30 rows)
    folds = build_expanding_window_folds(df, n_folds=4, val_size=30, gap_days=30)
    last_fold = folds[-1]

    df_split = df.copy()
    last_val_set = set(last_fold["val_order_ids"])
    df_split["split"] = np.where(df_split["order_id"].isin(last_val_set), "test", "train")
    final_info = select_final_train_rows(df_split, gap_days=30)

    assert set(final_info["train_order_ids"]) == set(last_fold["train_order_ids"])
    assert final_info["train_max_time"] == last_fold["train_max_time"]
    assert final_info["test_start"] == last_fold["val_min_time"]


def test_lock_guard_and_hash_verification(tmp_path: Path) -> None:
    model_file = tmp_path / "dummy.bin"
    model_file.write_bytes(b"frozen-model-bytes")
    real_hash = compute_file_sha256(model_file)

    verify_model_hashes(tmp_path, {"dummy.bin": real_hash})

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_model_hashes(tmp_path, {"dummy.bin": "0" * 64})

    lock_path = tmp_path / "TEST_EVALUATED.lock"
    guard_single_test_eval(lock_path)
    write_eval_lock(lock_path, model_hashes={"dummy.bin": real_hash}, n_test=10, n_train_final=50)

    with pytest.raises(RuntimeError, match="SUDAH pernah dilakukan"):
        guard_single_test_eval(lock_path)


def test_topk_precision_recall_and_ties() -> None:
    y_true = np.array([0, 0, 1, 1, 0])
    y_score = np.array([0.1, 0.2, 0.5, 0.9, 0.3])
    tk = compute_topk_metrics(y_true, y_score, k_frac=0.2)
    assert tk["precision_at_k"] == pytest.approx(1.0)
    assert tk["recall_at_k"] == pytest.approx(0.5)

    # Ties: mergesort keeps original index order
    y_tie = np.array([1, 0, 1, 0])
    s_tie = np.array([0.4, 0.4, 0.4, 0.4])
    tk_tie = compute_topk_metrics(y_tie, s_tie, k_frac=0.5)
    assert tk_tie["n_top_k"] == 2.0
    assert tk_tie["precision_at_k"] == pytest.approx(0.5)
    assert tk_tie["recall_at_k"] == pytest.approx(0.5)

    _, topk_df = evaluate_final_test_task_b(y_true, y_score, train_prevalence=0.1, top_k_fractions=(0.2,))
    assert topk_df["precision"].iloc[0] == pytest.approx(1.0)
    assert topk_df["recall"].iloc[0] == pytest.approx(0.5)


def test_model_card_uses_only_runtime_inputs() -> None:
    meta = {
        "variant": "H0",
        "feature_cols": ["f1", "f2"],
        "n_train_final": 123,
        "n_dropped_gap": 45,
        "train_min_time": "2017-01-01",
        "train_max_time": "2018-05-01",
        "gap_days": 30,
        "train_cutoff": "2018-05-02",
        "n_test": 67,
        "test_start": "2018-06-01",
        "test_max_time": "2018-07-01",
        "task_a_preset": "P_DEFAULT",
        "lgbm_seeds": [42, 7, 123],
        "lr_clip_quantiles": (0.01, 0.99),
    }
    task_a_1 = {
        "mae_seed_mean": 4.3210, "mae_seed_min": 4.3000, "mae_seed_max": 4.3400,
        "rmse_seed_mean": 6.5432, "r2_seed_mean": 0.2500, "skill_vs_dummy_seed_mean": 0.2100,
        "mae_mean_pred": 4.3100, "rmse_mean_pred": 6.5200, "dummy_mae": 5.4700, "dummy_rmse": 7.8000,
    }
    task_a_2 = {**task_a_1, "mae_seed_mean": 9.8765}
    task_b = {
        "test_prevalence": 0.0420, "train_prevalence": 0.0810, "roc_auc": 0.6789,
        "pr_auc": 0.0912, "pr_auc_lift": 2.1714, "dummy_roc_auc": 0.5, "dummy_pr_auc_lift": 1.0,
    }
    topk_df = pd.DataFrame([{
        "k_frac": 0.05, "n_flagged": 4, "flagged_frac": 0.0597,
        "precision": 0.25, "recall": 0.3333, "lift_vs_test_prevalence": 5.9524,
    }])

    md_1 = generate_model_card_markdown(
        config_meta=meta, task_a_summary=task_a_1, task_b_summary=task_b, topk_df=topk_df
    )
    md_2 = generate_model_card_markdown(
        config_meta=meta, task_a_summary=task_a_2, task_b_summary=task_b, topk_df=topk_df
    )
    assert "4.3210" in md_1 and "9.8765" not in md_1
    assert "9.8765" in md_2 and "4.3210" not in md_2
    assert "0.6789" in md_1


def test_rejects_test_targets_before_freeze() -> None:
    assert_no_test_targets_loaded({"X_train": 1, "y_train": 2})
    with pytest.raises(RuntimeError, match="must not exist"):
        assert_no_test_targets_loaded({"X_train": 1, "y_test": [0, 1]})
