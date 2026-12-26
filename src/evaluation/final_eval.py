"""Single-shot test evaluation, lock guard, hash verification, and model card generator."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Collection, Sequence

import numpy as np
import pandas as pd

from src.evaluation.closing import compute_topk_metrics
from src.evaluation.diagnostics_v2 import compute_skill_score
from src.evaluation.metrics import evaluate_classification, evaluate_regression
from src.models.final import compute_file_sha256


def guard_single_test_eval(lock_path: Path) -> None:
    """Abort if the single test evaluation lock file already exists."""
    if lock_path.exists():
        raise RuntimeError(
            f"Evaluasi test SUDAH pernah dilakukan (lock file ditemukan: {lock_path}). "
            "Evaluasi test hanya boleh dilakukan SATU KALI. Hapus file kunci secara manual "
            "hanya jika Anda sadar konsekuensinya (klaim evaluasi satu kali tidak lagi berlaku)."
        )


def verify_model_hashes(out_dir: Path, expected_hashes: dict[str, str]) -> None:
    """Verify every frozen model artifact on disk matches its recorded SHA-256 hash."""
    if not expected_hashes:
        raise ValueError("expected_hashes is empty.")
    for filename, expected_hash in expected_hashes.items():
        path = out_dir / filename
        if not path.is_file():
            raise RuntimeError(f"Frozen model file missing: {path}")
        actual_hash = compute_file_sha256(path)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"SHA-256 mismatch for {filename}: expected {expected_hash}, got {actual_hash}."
            )


def write_eval_lock(
    lock_path: Path,
    *,
    model_hashes: dict[str, str],
    n_test: int,
    n_train_final: int,
    notes: str = "Single final test evaluation completed under frozen config.",
) -> dict[str, Any]:
    """Write ``TEST_EVALUATED.lock`` after all test result artifacts are persisted."""
    payload: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_train_final": int(n_train_final),
        "n_test": int(n_test),
        "model_hashes_sha256": dict(model_hashes),
        "notes": notes,
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def evaluate_final_test_task_a(
    y_true: np.ndarray | pd.Series,
    preds_by_seed: dict[int, np.ndarray | pd.Series],
    dummy_pred: np.ndarray | pd.Series,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evaluate Task A per seed, mean across seeds (primary), and mean-prediction ensemble."""
    yt = np.asarray(y_true, dtype=np.float64)
    dp = np.asarray(dummy_pred, dtype=np.float64)
    if not preds_by_seed:
        raise ValueError("preds_by_seed is empty.")

    dummy_m = evaluate_regression(yt, dp)
    rows: list[dict[str, Any]] = []
    pred_arrays: list[np.ndarray] = []

    for seed in sorted(preds_by_seed):
        yp = np.asarray(preds_by_seed[seed], dtype=np.float64)
        pred_arrays.append(yp)
        m = evaluate_regression(yt, yp)
        rows.append(
            {
                "seed": int(seed),
                "mae": m["mae"],
                "rmse": m["rmse"],
                "r2": m["r2"],
                "dummy_mae": dummy_m["mae"],
                "skill_vs_dummy": compute_skill_score(m["mae"], dummy_m["mae"]),
            }
        )

    per_seed_df = pd.DataFrame(rows)
    mean_pred = np.mean(np.vstack(pred_arrays), axis=0)
    ens_m = evaluate_regression(yt, mean_pred)

    summary: dict[str, float] = {
        "n_test": float(len(yt)),
        "mae_seed_mean": float(per_seed_df["mae"].mean()),
        "mae_seed_min": float(per_seed_df["mae"].min()),
        "mae_seed_max": float(per_seed_df["mae"].max()),
        "rmse_seed_mean": float(per_seed_df["rmse"].mean()),
        "r2_seed_mean": float(per_seed_df["r2"].mean()),
        "skill_vs_dummy_seed_mean": float(per_seed_df["skill_vs_dummy"].mean()),
        "mae_mean_pred": float(ens_m["mae"]),
        "rmse_mean_pred": float(ens_m["rmse"]),
        "r2_mean_pred": float(ens_m["r2"]),
        "skill_vs_dummy_mean_pred": float(compute_skill_score(ens_m["mae"], dummy_m["mae"])),
        "dummy_mae": float(dummy_m["mae"]),
        "dummy_rmse": float(dummy_m["rmse"]),
        "dummy_r2": float(dummy_m["r2"]),
    }
    return per_seed_df, summary


def evaluate_final_test_task_b(
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray | pd.Series,
    *,
    train_prevalence: float,
    top_k_fractions: Sequence[float] = (0.05, 0.10),
    order_ids: Collection[str] | pd.Series | np.ndarray | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Evaluate Task B ranking metrics and top-k metrics without selecting a threshold."""
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=np.float64)
    cm = evaluate_classification(yt, ys, threshold=0.5)
    test_prev = float(cm["prevalence"])
    pr_auc_lift = float(cm["pr_auc"] / test_prev) if test_prev > 0 else float("nan")

    topk_rows: list[dict[str, Any]] = []
    for kf in top_k_fractions:
        tk = compute_topk_metrics(yt, ys, k_frac=float(kf), order_ids=order_ids)
        topk_rows.append(
            {
                "k_frac": float(kf),
                "n_samples": int(tk["n_samples"]),
                "n_flagged": int(tk["n_top_k"]),
                "flagged_frac": float(tk["flagged_frac"]),
                "n_positives_total": int(tk["n_positives_total"]),
                "n_positives_in_top_k": int(tk["n_positives_in_top_k"]),
                "prevalence_test": test_prev,
                "precision": float(tk["precision_at_k"]),
                "recall": float(tk["recall_at_k"]),
                "lift_vs_test_prevalence": float(tk["lift_at_k"]),
            }
        )
    topk_df = pd.DataFrame(topk_rows)

    summary: dict[str, float] = {
        "n_test": float(len(yt)),
        "n_positives_test": float(cm["n_positives"]),
        "train_prevalence": float(train_prevalence),
        "test_prevalence": test_prev,
        "roc_auc": float(cm["roc_auc"]),
        "pr_auc": float(cm["pr_auc"]),
        "pr_auc_lift": pr_auc_lift,
        "dummy_roc_auc": 0.5,
        "dummy_pr_auc_lift": 1.0,
    }
    return summary, topk_df


def compute_monthly_descriptive_tables(
    timestamps: pd.Series | np.ndarray,
    y_true_reg: np.ndarray | pd.Series,
    y_pred_reg: np.ndarray | pd.Series,
    y_true_clf: np.ndarray | pd.Series,
    y_score_clf: np.ndarray | pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build descriptive monthly summary tables for test period (not for decisions)."""
    ts = pd.to_datetime(pd.Series(timestamps), errors="coerce")
    if ts.isna().any():
        raise ValueError(f"timestamps contains {int(ts.isna().sum())} invalid/missing value(s).")
    ym = ts.dt.to_period("M").astype(str).to_numpy()

    yt_reg = np.asarray(y_true_reg, dtype=np.float64)
    yp_reg = np.asarray(y_pred_reg, dtype=np.float64)
    yt_clf = np.asarray(y_true_clf, dtype=int)
    ys_clf = np.asarray(y_score_clf, dtype=np.float64)

    reg_df = pd.DataFrame(
        {
            "purchase_ym": ym,
            "actual": yt_reg,
            "pred": yp_reg,
            "abs_error": np.abs(yp_reg - yt_reg),
        }
    )
    monthly_a = (
        reg_df.groupby("purchase_ym", as_index=False, sort=True)
        .agg(
            n_orders=("actual", "size"),
            actual_mean=("actual", "mean"),
            pred_mean=("pred", "mean"),
            mae=("abs_error", "mean"),
        )
        .sort_values("purchase_ym")
        .reset_index(drop=True)
    )
    monthly_a["note"] = "deskriptif, bukan dasar keputusan"

    clf_df = pd.DataFrame(
        {
            "purchase_ym": ym,
            "is_late": yt_clf,
            "score": ys_clf,
        }
    )
    monthly_b = (
        clf_df.groupby("purchase_ym", as_index=False, sort=True)
        .agg(
            n_orders=("is_late", "size"),
            prevalence=("is_late", "mean"),
            score_mean=("score", "mean"),
        )
        .sort_values("purchase_ym")
        .reset_index(drop=True)
    )
    monthly_b["note"] = "deskriptif, bukan dasar keputusan"

    return monthly_a, monthly_b


def generate_model_card_markdown(
    *,
    config_meta: dict[str, Any],
    task_a_summary: dict[str, float],
    task_b_summary: dict[str, float],
    topk_df: pd.DataFrame,
    comparison_df: pd.DataFrame | None = None,
) -> str:
    """Generate ``model_card.md`` strictly from runtime config and computed result values."""
    features = config_meta.get("feature_cols", [])
    topk_lines = [
        f"| top {r.k_frac * 100:.0f}% | {int(r.n_flagged)} | {r.flagged_frac:.4f} | "
        f"{r.precision:.4f} | {r.recall:.4f} | {r.lift_vs_test_prevalence:.4f} |"
        for r in topk_df.itertuples()
    ]
    comp_section = ""
    if comparison_df is not None and not comparison_df.empty:
        comp_header = "| Task | Metric | CV Gap 30 (user run) | Final Test |\n|---|---|---:|---:|"
        comp_rows = [
            f"| {r.task} | {r.metric} | {r.cv_gap30} | {r.test_value} |"
            for r in comparison_df.itertuples()
        ]
        comp_section = (
            "\n## Comparison vs Expanding-Window CV (Gap 30)\n\n"
            + comp_header
            + "\n"
            + "\n".join(comp_rows)
            + "\n"
        )

    lines = [
        "# SupplyChainIQ — Final Model Card (`models/final_v1`)",
        "",
        "## Purpose",
        "Final checkout-time prediction models for Olist Brazilian E-Commerce delivered orders:",
        "- **Task A (Regression):** predict `delivery_duration_days`.",
        "- **Task B (Risk Ranking):** score late-delivery risk (`is_late`, calendar-date definition).",
        "",
        "## Data & Split Protocol",
        f"- **Feature variant:** `{config_meta['variant']}` ({len(features)} features; no `hist_*` features, no timestamp anomaly flags).",
        f"- **Final training rows (`train`/`val` <= cutoff):** `{config_meta['n_train_final']}` (dropped due to gap: `{config_meta['n_dropped_gap']}`).",
        f"- **Training purchase range:** `{config_meta['train_min_time']}` to `{config_meta['train_max_time']}`.",
        f"- **Gap (`GAP_DAYS`):** `{config_meta['gap_days']}` days (`TRAIN_CUTOFF = {config_meta['train_cutoff']}`).",
        f"- **Held-out test rows:** `{config_meta['n_test']}`.",
        f"- **Test purchase range:** `{config_meta['test_start']}` to `{config_meta['test_max_time']}`.",
        "- **Single-shot evaluation:** test set evaluated **once** after all models and configuration were frozen with SHA-256 hashes.",
        "",
        "## Models & Parameters",
        f"- **Task A:** LightGBM L1 (`regression_l1`), preset `{config_meta['task_a_preset']}`, seeds `{config_meta['lgbm_seeds']}`, baseline `dummy_median`.",
        f"- **Task B:** Logistic Regression (`class_weight='balanced'`), train-fit numeric quantile clipping `{config_meta['lr_clip_quantiles']}`, scaling fit on final train rows only; baseline constant `train_prevalence`. No probability threshold is selected.",
        "",
        "## Single-Shot Test Results",
        "",
        "### Task A (`delivery_duration_days`)",
        "| Metric | Value |",
        "|---|---:|",
        f"| MAE (mean across seeds, primary) | {task_a_summary['mae_seed_mean']:.4f} |",
        f"| MAE (min / max across seeds) | {task_a_summary['mae_seed_min']:.4f} / {task_a_summary['mae_seed_max']:.4f} |",
        f"| RMSE (mean across seeds) | {task_a_summary['rmse_seed_mean']:.4f} |",
        f"| R² (mean across seeds) | {task_a_summary['r2_seed_mean']:.4f} |",
        f"| Skill vs dummy (mean across seeds) | {task_a_summary['skill_vs_dummy_seed_mean']:.4f} |",
        f"| MAE (mean-prediction ensemble) | {task_a_summary['mae_mean_pred']:.4f} |",
        f"| RMSE (mean-prediction ensemble) | {task_a_summary['rmse_mean_pred']:.4f} |",
        f"| Dummy median MAE | {task_a_summary['dummy_mae']:.4f} |",
        f"| Dummy median RMSE | {task_a_summary['dummy_rmse']:.4f} |",
        "",
        "### Task B (`is_late` risk ranking)",
        "| Metric | Value |",
        "|---|---:|",
        f"| Test prevalence | {task_b_summary['test_prevalence']:.4f} |",
        f"| Train prevalence (dummy constant score) | {task_b_summary['train_prevalence']:.4f} |",
        f"| ROC-AUC | {task_b_summary['roc_auc']:.4f} |",
        f"| PR-AUC | {task_b_summary['pr_auc']:.4f} |",
        f"| PR-AUC lift vs test prevalence | {task_b_summary['pr_auc_lift']:.4f} |",
        f"| Dummy ROC-AUC / PR-AUC lift | {task_b_summary['dummy_roc_auc']:.4f} / {task_b_summary['dummy_pr_auc_lift']:.4f} |",
        "",
        "#### Top-k Ranking Metrics (Test)",
        "| Rule | Flagged | Flagged Frac | Precision | Recall | Lift vs Test Prev |",
        "|---|---:|---:|---:|---:|---:|",
        *topk_lines,
        comp_section.rstrip(),
        "",
        "## Assumptions & Limitations",
        "- Availability of `order_estimated_delivery_date` at checkout is supported by secondary dataset documentation, not proven from the raw data itself.",
        "- Task B is intended strictly for **risk ranking** (no probability decision threshold is chosen or calibrated).",
        "- Observed ranking and regression performance are moderate; operational use should account for temporal drift.",
        "- The test period is chronologically newer than validation and training data.",
        "- Extreme-duration delivered orders were **not** removed from training or official evaluation.",
        "- Models cover delivered orders only and do not predict canceled or failed deliveries, nor real-time GPS ETA.",
        "",
        "## Isolation Statement",
        "Test labels were loaded only inside the single guarded evaluation cell after model artifacts and `final_config.json` (with SHA-256 hashes) were frozen on disk.",
        "",
    ]
    return "\n".join(lines)
