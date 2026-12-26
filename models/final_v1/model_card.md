# SupplyChainIQ — Final Model Card (`models/final_v1`)

## Purpose
Final checkout-time prediction models for Olist Brazilian E-Commerce delivered orders:
- **Task A (Regression):** predict `delivery_duration_days`.
- **Task B (Risk Ranking):** score late-delivery risk (`is_late`, calendar-date definition).

## Data & Split Protocol
- **Feature variant:** `H0` (25 features; no `hist_*` features, no timestamp anomaly flags).
- **Final training rows (`train`/`val` <= cutoff):** `76576` (dropped due to gap: `5423`).
- **Training purchase range:** `2016-09-15 12:16:38` to `2018-05-22 08:35:42`.
- **Gap (`GAP_DAYS`):** `30` days (`TRAIN_CUTOFF = 2018-05-22 08:41:07`).
- **Held-out test rows:** `14471`.
- **Test purchase range:** `2018-06-21 08:41:07` to `2018-08-29 15:00:37`.
- **Single-shot evaluation:** test set evaluated **once** after all models and configuration were frozen with SHA-256 hashes.

## Models & Parameters
- **Task A:** LightGBM L1 (`regression_l1`), preset `P_DEFAULT`, seeds `[42, 7, 123]`, baseline `dummy_median`.
- **Task B:** Logistic Regression (`class_weight='balanced'`), train-fit numeric quantile clipping `[0.01, 0.99]`, scaling fit on final train rows only; baseline constant `train_prevalence`. No probability threshold is selected.

## Single-Shot Test Results

### Task A (`delivery_duration_days`)
| Metric | Value |
|---|---:|
| MAE (mean across seeds, primary) | 3.7841 |
| MAE (min / max across seeds) | 3.7702 / 3.7924 |
| RMSE (mean across seeds) | 5.2907 |
| R² (mean across seeds) | 0.0616 |
| Skill vs dummy (mean across seeds) | 0.2283 |
| MAE (mean-prediction ensemble) | 3.7798 |
| RMSE (mean-prediction ensemble) | 5.2848 |
| Dummy median MAE | 4.9036 |
| Dummy median RMSE | 6.1403 |

### Task B (`is_late` risk ranking)
| Metric | Value |
|---|---:|
| Test prevalence | 0.0428 |
| Train prevalence (dummy constant score) | 0.0763 |
| ROC-AUC | 0.6008 |
| PR-AUC | 0.0723 |
| PR-AUC lift vs test prevalence | 1.6874 |
| Dummy ROC-AUC / PR-AUC lift | 0.5000 / 1.0000 |

#### Top-k Ranking Metrics (Test)
| Rule | Flagged | Flagged Frac | Precision | Recall | Lift vs Test Prev |
|---|---:|---:|---:|---:|---:|
| top 5% | 724 | 0.0500 | 0.1091 | 0.1274 | 2.5468 |
| top 10% | 1448 | 0.1001 | 0.0787 | 0.1839 | 1.8376 |

## Comparison vs Expanding-Window CV (Gap 30)

| Task | Metric | CV Gap 30 (user run) | Final Test |
|---|---|---:|---:|
| A (LGBM L1 H0) | MAE (mean seeds) | 5.335 | 3.7841 |
| A (LGBM L1 H0) | skill_vs_dummy | 0.203 | 0.2283 |
| B (LR clip H0) | ROC-AUC | 0.679 | 0.6008 |
| B (LR clip H0) | PR-AUC lift | 2.05 | 1.6874 |
| B (LR clip H0) | precision@5% | 0.229 | 0.1091 |
| B (LR clip H0) | recall@5% | 0.152 | 0.1274 |
| B (LR clip H0) | precision@10% | 0.199 | 0.0787 |

## Assumptions & Limitations
- Availability of `order_estimated_delivery_date` at checkout is supported by secondary dataset documentation, not proven from the raw data itself.
- Task B is intended strictly for **risk ranking** (no probability decision threshold is chosen or calibrated).
- Observed ranking and regression performance are moderate; operational use should account for temporal drift.
- The test period is chronologically newer than validation and training data.
- Extreme-duration delivered orders were **not** removed from training or official evaluation.
- Models cover delivered orders only and do not predict canceled or failed deliveries, nor real-time GPS ETA.

## Isolation Statement
Test labels were loaded only inside the single guarded evaluation cell after model artifacts and `final_config.json` (with SHA-256 hashes) were frozen on disk.
