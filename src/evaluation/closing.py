"""Closing-experiment evaluation helpers for Notebook 11 (non-test only).

All functions are additive and leave existing evaluation modules unchanged.
"""

from __future__ import annotations

from typing import Any, Collection, Sequence

import numpy as np
import pandas as pd

from src.evaluation.diagnostics import precision_at_k
from src.evaluation.metrics import evaluate_classification, select_f1_threshold


def assert_no_test_ids(
    order_ids: Collection[str] | pd.Series | np.ndarray,
    test_order_ids: Collection[str] | None,
    *,
    context: str = "input",
) -> None:
    """Raise ``ValueError`` if any ``order_id`` overlaps with ``test_order_ids``."""
    if test_order_ids is None:
        return
    test_set = set(test_order_ids)
    if not test_set:
        return
    leaked = set(order_ids).intersection(test_set)
    if leaked:
        raise ValueError(
            f"Test set leakage detected in {context}: {len(leaked)} test order_id(s) found."
        )


def compute_topk_metrics(
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray | pd.Series,
    k_frac: float = 0.05,
    *,
    order_ids: Collection[str] | pd.Series | np.ndarray | None = None,
    test_order_ids: Collection[str] | None = None,
) -> dict[str, float]:
    """Compute top-k ranking metrics (precision, recall, lift, flagged fraction).

    Delegates ranking and tie-breaking to
    :func:`src.evaluation.diagnostics.precision_at_k`, which sorts by
    descending ``y_score`` using deterministic ``mergesort`` and selects the
    first ``max(1, ceil(n_samples * k_frac))`` rows.

    Parameters
    ----------
    y_true:
        Binary ground-truth labels (0 or 1).
    y_score:
        Predicted positive-class probabilities or continuous risk scores.
    k_frac:
        Fraction of orders to flag in ``(0, 1]``.
    order_ids:
        Optional order IDs aligned with ``y_true`` for test-isolation checking.
    test_order_ids:
        Optional held-out test ``order_id`` collection.

    Returns
    -------
    dict[str, float]
        Dictionary containing ``k_frac``, ``n_samples``, ``n_top_k``,
        ``flagged_frac``, ``n_positives_total``, ``n_positives_in_top_k``,
        ``prevalence``, ``precision_at_k``, ``recall_at_k``, and ``lift_at_k``.
    """
    if order_ids is not None and test_order_ids is not None:
        assert_no_test_ids(order_ids, test_order_ids, context="compute_topk_metrics")

    res = precision_at_k(y_true, y_score, k_frac=k_frac)
    n_samples = res["n_samples"]
    n_top_k = res["n_top_k"]
    res["flagged_frac"] = float(n_top_k / n_samples) if n_samples > 0 else float("nan")
    return res


def compute_gap_deltas(
    df: pd.DataFrame,
    metric_cols: Sequence[str],
    group_cols: Sequence[str],
    *,
    gap_col: str = "gap_days",
    base_gap: float | int = 0,
    target_gap: float | int = 30,
    fold_col: str = "fold",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-fold and summary deltas ``metric(target_gap) - metric(base_gap)``.

    Parameters
    ----------
    df:
        Fold-level evaluation DataFrame containing both ``base_gap`` and
        ``target_gap`` rows.
    metric_cols:
        Numeric metric column names for which deltas are calculated.
    group_cols:
        Grouping columns identifying comparable model/variant/preset series.
    gap_col:
        Column storing the embargo gap in days.
    base_gap:
        Baseline gap value (default ``0``).
    target_gap:
        Comparison gap value (default ``30``).
    fold_col:
        Column storing CV fold identifiers.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(per_fold_delta_df, summary_delta_df)``.
    """
    needed = set(group_cols) | set(metric_cols) | {gap_col, fold_col}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {sorted(missing)}")
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    g_cols = list(group_cols)
    m_cols = list(metric_cols)
    join_cols = [*g_cols, fold_col]

    # Average first in case multiple seeds are present per (group, fold, gap)
    agg = df.groupby([*join_cols, gap_col], as_index=False, dropna=False)[m_cols].mean()

    base_df = agg[agg[gap_col] == base_gap][[*join_cols, *m_cols]].copy()
    targ_df = agg[agg[gap_col] == target_gap][[*join_cols, *m_cols]].copy()

    if base_df.empty or targ_df.empty:
        raise ValueError(
            f"Both base_gap={base_gap} and target_gap={target_gap} must be present in {gap_col!r}."
        )

    merged = targ_df.merge(
        base_df,
        on=join_cols,
        how="inner",
        suffixes=("_target", "_base"),
    )
    if merged.empty:
        raise ValueError("No matching (group, fold) pairs found between target_gap and base_gap.")

    fold_rows: dict[str, Any] = {col: merged[col] for col in join_cols}
    fold_rows["gap_base"] = base_gap
    fold_rows["gap_target"] = target_gap
    for m in m_cols:
        fold_rows[f"{m}_gap{base_gap}"] = merged[f"{m}_base"]
        fold_rows[f"{m}_gap{target_gap}"] = merged[f"{m}_target"]
        fold_rows[f"{m}_delta"] = merged[f"{m}_target"] - merged[f"{m}_base"]

    per_fold_df = pd.DataFrame(fold_rows).sort_values(join_cols).reset_index(drop=True)

    sum_rows: list[dict[str, Any]] = []
    for key, sub in per_fold_df.groupby(g_cols, dropna=False, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        row: dict[str, Any] = dict(zip(g_cols, key))
        row["gap_base"] = base_gap
        row["gap_target"] = target_gap
        row["n_folds"] = int(len(sub))
        for m in m_cols:
            vals = sub[f"{m}_delta"].to_numpy(dtype=np.float64)
            row[f"{m}_delta_mean"] = float(np.nanmean(vals))
            row[f"{m}_delta_min"] = float(np.nanmin(vals))
            row[f"{m}_delta_max"] = float(np.nanmax(vals))
            row[f"{m}_delta_range"] = float(np.nanmax(vals) - np.nanmin(vals))
        sum_rows.append(row)

    summary_df = pd.DataFrame(sum_rows)
    return per_fold_df, summary_df


def select_oof_threshold_and_evaluate(
    oof_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    *,
    y_col: str = "y_true",
    score_col: str = "y_score",
    fold_col: str = "fold",
    order_id_col: str = "order_id",
    oof_folds: Sequence[int] = (1, 2, 3),
    eval_fold: int = 4,
    test_order_ids: Collection[str] | None = None,
    num_grid: int = 199,
) -> dict[str, Any]:
    """Select max-F1 threshold strictly on ``oof_folds`` and evaluate on ``eval_fold``.

    Enforces:
    - Zero overlap with ``test_order_ids`` (raises ``ValueError``).
    - ``eval_fold`` is not in ``oof_folds`` (raises ``ValueError``).
    - Disjoint ``order_id`` sets between the OOF threshold-selection pool and
      the evaluation fold (raises ``ValueError``).
    """
    required_cols = {y_col, score_col, fold_col, order_id_col}
    for name, frame in (("oof_df", oof_df), ("eval_df", eval_df)):
        missing = required_cols - set(frame.columns)
        if missing:
            raise ValueError(f"Missing required column(s) in {name}: {sorted(missing)}")

    assert_no_test_ids(oof_df[order_id_col], test_order_ids, context="oof_df")
    assert_no_test_ids(eval_df[order_id_col], test_order_ids, context="eval_df")

    oof_fold_set = {int(f) for f in oof_folds}
    eval_fold_int = int(eval_fold)
    if eval_fold_int in oof_fold_set:
        raise ValueError(
            f"Leakage detected: eval_fold={eval_fold_int} must not be inside "
            f"oof_folds={sorted(oof_fold_set)}."
        )

    oof_pool = oof_df[oof_df[fold_col].astype(int).isin(oof_fold_set)].copy()
    eval_slice = eval_df[eval_df[fold_col].astype(int) == eval_fold_int].copy()

    if oof_pool.empty:
        raise ValueError(f"OOF pool is empty for oof_folds={sorted(oof_fold_set)}.")
    if eval_slice.empty:
        raise ValueError(f"Evaluation slice is empty for eval_fold={eval_fold_int}.")

    overlap_ids = set(oof_pool[order_id_col]).intersection(set(eval_slice[order_id_col]))
    if overlap_ids:
        raise ValueError(
            f"Leakage detected: {len(overlap_ids)} order_id(s) overlap between "
            "OOF threshold pool and evaluation fold."
        )

    best_thr, oof_f1 = select_f1_threshold(
        oof_pool[y_col].to_numpy(dtype=int),
        oof_pool[score_col].to_numpy(dtype=np.float64),
        num_grid=num_grid,
    )

    eval_metrics = evaluate_classification(
        eval_slice[y_col].to_numpy(dtype=int),
        eval_slice[score_col].to_numpy(dtype=np.float64),
        threshold=best_thr,
    )
    flagged_count = int(eval_metrics["tp"] + eval_metrics["fp"])
    n_eval = int(eval_metrics["n_samples"])

    return {
        "oof_folds": ",".join(str(f) for f in sorted(oof_fold_set)),
        "n_oof_pool": int(len(oof_pool)),
        "oof_prevalence": float(oof_pool[y_col].astype(int).mean()),
        "threshold_oof": float(best_thr),
        "oof_f1": float(oof_f1),
        "eval_fold": eval_fold_int,
        "n_eval": n_eval,
        "prevalence_eval": float(eval_metrics["prevalence"]),
        "flagged_count": flagged_count,
        "flagged_frac": float(flagged_count / n_eval) if n_eval > 0 else float("nan"),
        "precision": float(eval_metrics["precision"]),
        "recall": float(eval_metrics["recall"]),
        "f1": float(eval_metrics["f1"]),
        "tn": int(eval_metrics["tn"]),
        "fp": int(eval_metrics["fp"]),
        "fn": int(eval_metrics["fn"]),
        "tp": int(eval_metrics["tp"]),
    }


def compute_win_counts_with_preset(
    cv_df: pd.DataFrame,
    *,
    baseline_model: str,
    baseline_variant: str,
    baseline_preset: str,
    metric_col: str,
    higher_is_better: bool = True,
    model_col: str = "model",
    variant_col: str = "variant",
    preset_col: str = "preset",
    fold_col: str = "fold",
    atol: float = 1e-12,
) -> pd.DataFrame:
    """Count per-fold wins/ties/losses vs a reference ``(model, variant, preset)``.

    Multiple seeds inside the same ``(model, variant, preset, fold)`` are
    averaged before paired fold comparisons.
    """
    needed = {model_col, variant_col, preset_col, fold_col, metric_col}
    missing = needed - set(cv_df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {sorted(missing)}")
    if cv_df.empty:
        raise ValueError("Input DataFrame is empty.")

    fold_means = (
        cv_df.groupby([model_col, variant_col, preset_col, fold_col], as_index=False, dropna=False)[
            metric_col
        ]
        .mean()
    )

    base_mask = (
        (fold_means[model_col] == baseline_model)
        & (fold_means[variant_col] == baseline_variant)
        & (fold_means[preset_col] == baseline_preset)
    )
    base_df = fold_means.loc[base_mask, [fold_col, metric_col]].rename(
        columns={metric_col: "_base"}
    )
    if base_df.empty:
        raise ValueError(
            f"Reference configuration not found: model={baseline_model!r}, "
            f"variant={baseline_variant!r}, preset={baseline_preset!r}."
        )

    rows: list[dict[str, Any]] = []
    for (m_name, v_name, p_name), sub in fold_means.groupby(
        [model_col, variant_col, preset_col], dropna=False, sort=False
    ):
        if m_name == baseline_model and v_name == baseline_variant and p_name == baseline_preset:
            continue
        paired = base_df.merge(
            sub[[fold_col, metric_col]].rename(columns={metric_col: "_cand"}),
            on=fold_col,
            how="inner",
        ).dropna()
        if paired.empty:
            continue

        deltas = (paired["_cand"] - paired["_base"]).to_numpy(dtype=np.float64)
        ties = int(np.sum(np.abs(deltas) <= atol))
        if higher_is_better:
            wins = int(np.sum(deltas > atol))
            losses = int(np.sum(deltas < -atol))
        else:
            wins = int(np.sum(deltas < -atol))
            losses = int(np.sum(deltas > atol))

        rows.append(
            {
                "model": m_name,
                "variant": v_name,
                "preset": p_name,
                "baseline_model": baseline_model,
                "baseline_variant": baseline_variant,
                "baseline_preset": baseline_preset,
                "metric": metric_col,
                "higher_is_better": bool(higher_is_better),
                "n_folds": int(len(paired)),
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "mean_delta": float(np.mean(deltas)),
                "min_delta": float(np.min(deltas)),
                "max_delta": float(np.max(deltas)),
            }
        )

    return pd.DataFrame(rows)
