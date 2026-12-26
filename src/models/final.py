"""Final training, temporal gap selection, and model-freezing utilities (Notebook 12).

Locked protocol
---------------
- Feature variant: ``H0`` (= ``V4``, 25 features; no ``hist_*`` and no timestamp
  anomaly flags).
- Final training rows: orders in ``split in ("train", "val")`` with
  ``order_purchase_timestamp <= (min_test_purchase_time - Timedelta(days=gap_days))``.
  Matches the exact cutoff rule in :func:`src.data.temporal_cv.build_expanding_window_folds`.
- Preprocessing (imputation, clipping, scaling) is fit strictly on final
  training rows. Test rows never participate in any fit.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Collection, Sequence

import joblib
import numpy as np
import pandas as pd

from src.models.baselines import build_classification_models, build_regression_models
from src.models.lgbm_presets import get_lgbm_preset_params


def assert_no_test_targets_loaded(
    namespace: dict[str, object],
    forbidden_names: Sequence[str] = (
        "y_test",
        "y_test_reg",
        "y_test_clf",
        "test_targets",
        "targets_test",
    ),
) -> None:
    """Raise ``RuntimeError`` if any test-target variable exists before model freezing."""
    present = [name for name in forbidden_names if name in namespace]
    if present:
        raise RuntimeError(
            "Test target variable(s) must not exist in namespace before model freezing "
            f"and the single guarded test-evaluation cell: {present}."
        )


def select_final_train_rows(
    df: pd.DataFrame,
    *,
    order_id_col: str = "order_id",
    time_col: str = "order_purchase_timestamp",
    split_col: str = "split",
    train_splits: Sequence[str] = ("train", "val"),
    test_split: str = "test",
    gap_days: float = 30.0,
) -> dict[str, Any]:
    """Select final training rows strictly prior to ``TEST_START - gap_days``.

    Uses only ``order_id``, ``split``, and ``time_col`` for test rows (never
    test labels or test feature values). Cutoff inequality ``<=`` matches
    :func:`src.data.temporal_cv.build_expanding_window_folds`.
    """
    if gap_days < 0:
        raise ValueError(f"gap_days must be >= 0 (got {gap_days}).")

    required_cols = {order_id_col, time_col, split_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {sorted(missing)}")
    if df.empty:
        raise ValueError("Input DataFrame is empty.")
    if df[order_id_col].isna().any():
        raise ValueError(f"Column {order_id_col!r} contains missing values.")
    if df[order_id_col].duplicated().any():
        raise ValueError(f"Column {order_id_col!r} contains duplicate values.")

    work = df[[order_id_col, time_col, split_col]].copy()
    work[time_col] = pd.to_datetime(work[time_col], errors="coerce")
    if work[time_col].isna().any():
        n_bad = int(work[time_col].isna().sum())
        raise ValueError(f"Column {time_col!r} contains {n_bad} missing/invalid timestamp(s).")

    test_rows = work[work[split_col] == test_split]
    if test_rows.empty:
        raise ValueError(f"No rows found for test split {test_split!r}.")
    train_val_rows = work[work[split_col].isin(set(train_splits))]
    if train_val_rows.empty:
        raise ValueError(f"No rows found for training splits {list(train_splits)}.")

    test_start = test_rows[time_col].min()
    test_max = test_rows[time_col].max()
    train_cutoff = test_start - pd.Timedelta(days=float(gap_days))

    final_train_rows = train_val_rows[train_val_rows[time_col] <= train_cutoff].sort_values(
        by=[time_col, order_id_col],
        ascending=[True, True],
        kind="mergesort",
    )
    if final_train_rows.empty:
        raise ValueError(
            f"No training rows remain after applying gap_days={gap_days} "
            f"(train_cutoff={train_cutoff})."
        )

    train_ids = final_train_rows[order_id_col].tolist()
    test_ids = test_rows[order_id_col].tolist()
    if not set(train_ids).isdisjoint(set(test_ids)):
        raise RuntimeError("Overlap detected between final train_order_ids and test_order_ids.")

    train_max = final_train_rows[time_col].max()
    if train_max > train_cutoff:
        raise RuntimeError(
            f"Gap constraint violated: train_max={train_max} > train_cutoff={train_cutoff}."
        )
    if train_max > test_start:
        raise RuntimeError(
            f"Chronology violated: train_max={train_max} > test_start={test_start}."
        )

    return {
        "train_order_ids": train_ids,
        "test_order_ids": test_ids,
        "test_start": test_start,
        "test_max_time": test_max,
        "train_cutoff": train_cutoff,
        "train_min_time": final_train_rows[time_col].min(),
        "train_max_time": train_max,
        "n_train_val_total": int(len(train_val_rows)),
        "n_train_final": int(len(final_train_rows)),
        "n_dropped_gap": int(len(train_val_rows) - len(final_train_rows)),
        "n_test": int(len(test_rows)),
        "gap_days": float(gap_days),
    }


def train_final_task_a(
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    *,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    seeds: Sequence[int] = (42, 7, 123),
    use_gpu: bool = False,
    preset_name: str = "P_DEFAULT",
) -> dict[str, Any]:
    """Train final Task A LightGBM L1 pipelines across fixed seeds plus dummy median."""
    y_arr = np.asarray(y_train, dtype=np.float64)
    if len(X_train) != len(y_arr):
        raise ValueError("Length mismatch between X_train and y_train.")
    if np.isnan(y_arr).any():
        raise ValueError("y_train contains NaN values.")

    preset_params = get_lgbm_preset_params(preset_name)
    lgbm_extra = {**preset_params, "objective": "regression_l1"}

    models_by_seed: dict[int, object] = {}
    dummy_model = None
    for idx, seed in enumerate(seeds):
        built = build_regression_models(
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            random_state=int(seed),
            use_gpu=use_gpu,
            lgbm_extra_params=lgbm_extra,
        )
        lgb_pipe = built["lightgbm"]
        lgb_pipe.fit(X_train, y_arr)
        models_by_seed[int(seed)] = lgb_pipe
        if idx == 0:
            dummy_model = built["dummy_median"]
            dummy_model.fit(X_train, y_arr)

    return {
        "models_by_seed": models_by_seed,
        "dummy_model": dummy_model,
        "dummy_median": float(np.median(y_arr)),
        "lgbm_params": lgbm_extra,
    }


def train_final_task_b(
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    *,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    random_state: int = 42,
    use_gpu: bool = False,
    lr_clip_quantiles: tuple[float, float] = (0.01, 0.99),
) -> dict[str, Any]:
    """Train final Task B clipped Logistic Regression pipeline plus dummy prior."""
    y_arr = np.asarray(y_train, dtype=int)
    if len(X_train) != len(y_arr):
        raise ValueError("Length mismatch between X_train and y_train.")

    built = build_classification_models(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        random_state=int(random_state),
        use_gpu=use_gpu,
        lr_clip_quantiles=lr_clip_quantiles,
    )
    lr_pipe = built["logistic_regression"]
    lr_pipe.fit(X_train, y_arr)

    dummy_model = built["dummy_prior"]
    dummy_model.fit(X_train, y_arr)

    # Extract fitted clip bounds strictly from training data for auditing/logging
    clip_bounds: dict[str, dict[str, float]] = {}
    preproc = lr_pipe.named_steps["preprocess"]
    if "num" in preproc.named_transformers_:
        num_pipe = preproc.named_transformers_["num"]
        if "clipper" in num_pipe.named_steps:
            clipper = num_pipe.named_steps["clipper"]
            for col, lo, hi in zip(numeric_cols, clipper.lower_, clipper.upper_):
                clip_bounds[str(col)] = {"lower": float(lo), "upper": float(hi)}

    return {
        "lr_model": lr_pipe,
        "dummy_model": dummy_model,
        "train_prevalence": float(y_arr.mean()),
        "clip_bounds": clip_bounds,
        "lr_params": lr_pipe.named_steps["model"].get_params(),
    }


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze_final_artifacts(
    out_dir: Path,
    *,
    task_a_models_by_seed: dict[int, object],
    task_a_dummy: object,
    task_b_model: object,
    task_b_dummy: object,
    config_metadata: dict[str, Any],
    config_filename: str = "final_config.json",
) -> dict[str, Any]:
    """Save trained final models to ``out_dir``, compute SHA-256 hashes, and write config JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_files: list[Path] = []
    for seed, pipe in sorted(task_a_models_by_seed.items()):
        p = out_dir / f"task_a_lgbm_l1_seed{int(seed)}.joblib"
        joblib.dump(pipe, p)
        saved_files.append(p)

    p_da = out_dir / "task_a_dummy_median.joblib"
    joblib.dump(task_a_dummy, p_da)
    saved_files.append(p_da)

    p_b = out_dir / "task_b_lr_clip.joblib"
    joblib.dump(task_b_model, p_b)
    saved_files.append(p_b)

    p_db = out_dir / "task_b_dummy_prior.joblib"
    joblib.dump(task_b_dummy, p_db)
    saved_files.append(p_db)

    model_hashes = {p.name: compute_file_sha256(p) for p in saved_files}
    frozen_config = dict(config_metadata)
    frozen_config["model_hashes_sha256"] = model_hashes

    cfg_path = out_dir / config_filename
    cfg_path.write_text(json.dumps(frozen_config, indent=2, default=str), encoding="utf-8")
    return frozen_config
