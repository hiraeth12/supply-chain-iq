# SupplyChainIQ — Project Handover & Development Context

## 1. Project Overview

**Project Name:** SupplyChainIQ  
**Project Type:** AI-Powered Supply Chain Intelligence & Logistics Agent  
**Portfolio Target:** AI Agent Machine Learning Engineer Graduate — Global E-Commerce, Supply Chain and Logistics (2027 Start), TikTok.

### Project Objective

Build an intelligent supply chain and logistics system that combines predictive machine learning, operational data analysis, knowledge graphs, and AI agents.

The system aims to help logistics operators understand delivery performance, predict potential delivery problems, and support operational decision-making.

This project must demonstrate actual machine learning and engineering capabilities, not merely a dashboard or an LLM wrapper.

### Target Capabilities

1. Delivery Time / ETA Prediction.
2. Late Delivery Prediction.
3. Delivery Risk Analysis.
4. Logistics Issue Diagnosis using AI Agents.
5. Logistics Knowledge Graph.
6. Operational Decision Support.

Important limitation: The initial dataset is historical and does not contain live courier GPS trajectories. Therefore, the initial system must not claim to provide real-time GPS-based ETA predictions.

---

## 2. Target Job Requirements

The project is designed to demonstrate skills relevant to the following areas:

- Machine Learning and Deep Learning.
- Classification and Regression.
- Time-Series Forecasting.
- Operations Research and Optimization.
- LLM and AI Agent Development.
- Agent + Skill Framework.
- Logistics Issue Diagnosis.
- Supply Chain Intelligence.
- Data Analysis and Feature Engineering.
- Python-based ML engineering.

The project should prioritize technically defensible implementations over adding technologies merely to make the architecture look complex.

---

## 3. Dataset Information

**Dataset:** Brazilian E-Commerce Public Dataset by Olist.

**Source:**  
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

The dataset contains historical Brazilian e-commerce transactions and logistics information.

### Available CSV Files

| Dataset | Purpose |
|---|---|
| olist_orders_dataset.csv | Order status and timestamps |
| olist_order_items_dataset.csv | Products and shipping costs per order |
| olist_customers_dataset.csv | Customer information |
| olist_sellers_dataset.csv | Seller information |
| olist_products_dataset.csv | Product information |
| olist_geolocation_dataset.csv | Geographic coordinates |
| olist_order_payments_dataset.csv | Payment information |
| olist_order_reviews_dataset.csv | Customer reviews |
| product_category_name_translation.csv | Product category translations |

### Initial Dataset Dimensions

| Dataset | Rows | Columns |
|---|---:|---:|
| Customers | 99,441 | 5 |
| Geolocation | 1,000,163 | 5 |
| Orders | 99,441 | 8 |
| Order Items | 112,650 | 7 |
| Payments | 103,886 | 5 |
| Reviews | 99,224 | 7 |
| Products | 32,951 | 9 |
| Sellers | 3,095 | 4 |
| Category Translation | 71 | 2 |

These values are based on the actual dataset inspection performed during development.

### Initial Data Quality Findings

Missing values observed:

- Orders:
  - order_approved_at: 160
  - order_delivered_carrier_date: 1,783
  - order_delivered_customer_date: 2,965
- Products:
  - Several product attributes have 610 missing values.
  - Product weight and dimensions have 2 missing values each.
- Reviews:
  - review_comment_title: 87,656
  - review_comment_message: 58,247

The other inspected columns did not contain missing values.

Do not assume missing values have already been handled.

---

## 4. Project Directory Structure

Current project structure:

```text
supply-chain-iq/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   └── 03_feature_engineering.ipynb
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   └── evaluation/
│
├── models/
│
├── app/
│
├── tests/
│
├── requirements.txt
├── README.md
└── .gitignore
```

### Directory Responsibilities

- `data/raw/`: Original downloaded CSV files.
- `data/processed/`: Cleaned and transformed datasets.
- `data/external/`: Additional external datasets.
- `notebooks/`: Exploratory analysis and experimentation.
- `src/`: Reusable Python implementation.
- `models/`: Saved trained model artifacts.
- `app/`: Application and API implementation.
- `tests/`: Unit and integration tests.

---

## 5. Completed Data Exploration and Validation

### 5.1 Primary Key Validation

The following columns were checked:

| Table | Primary Key | Unique |
|---|---|---|
| Orders | order_id | True |
| Customers | customer_id | True |
| Sellers | seller_id | True |
| Products | product_id | True |

All checked primary keys were unique.

### 5.2 Order Status Distribution

| Order Status | Count |
|---|---:|
| delivered | 96,478 |
| shipped | 1,107 |
| canceled | 625 |
| unavailable | 609 |
| invoiced | 314 |
| processing | 301 |
| created | 5 |
| approved | 2 |
| **Total** | **99,441** |

Approximately 97.02% of orders have the delivered status.

### 5.3 Order Items Distribution

The number of items per order was analyzed.

| Statistic | Result |
|---|---:|
| Count | 98,666 |
| Mean | 1.141731 |
| Standard Deviation | 0.538452 |
| Minimum | 1 |
| 25th Percentile | 1 |
| Median | 1 |
| 75th Percentile | 1 |
| Maximum | 21 |

Most orders contain one item.

Consequently, the raw order items table must be aggregated before merging it into an order-level dataset.

### 5.4 Foreign Key Validation

The following relationships were validated:

| Relationship | Unmatched Records |
|---|---:|
| Orders → Customers | 0 |
| Order Items → Orders | 0 |
| Order Items → Products | 0 |
| Order Items → Sellers | 0 |

All checked foreign key relationships passed validation.

This does not automatically validate relationships that were not checked.

---

## 6. Order Items Aggregation

The order items dataset was aggregated using `order_id` as the grouping key.

Implementation:

```python
order_items_agg = (
    items.groupby("order_id")
    .agg(
        total_items=("order_item_id", "count"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        unique_products=("product_id", "nunique"),
        unique_sellers=("seller_id", "nunique")
    )
    .reset_index()
)
```

### Actual Results

| Metric | Result |
|---|---:|
| Unique Order IDs | True |
| Count | 98,666 |
| Average Total Items | 1.141731 |
| Average Total Price | 137.754076 |
| Average Total Freight | 22.823562 |
| Maximum Total Items | 21 |
| Maximum Total Price | 13,440 |
| Maximum Total Freight | 1,794.96 |

Aggregation validation passed.

---

## 7. Master Dataset Construction

The initial master dataset was constructed using:

1. Delivered orders.
2. Customer information.
3. Aggregated order item information.

Implementation:

```python
delivered_orders = orders[
    orders["order_status"] == "delivered"
].copy()

master_df = delivered_orders.merge(
    customers,
    on="customer_id",
    how="left"
)

master_df = master_df.merge(
    order_items_agg,
    on="order_id",
    how="left"
)
```

### Actual Validation Results

| Validation | Expected | Actual |
|---|---:|---:|
| Delivered Orders | 96,478 | 96,478 |
| Master Dataset Rows | 96,478 | 96,478 |
| Duplicate Order IDs | 0 | 0 |

**Status: PASSED**

The master dataset contains one row per delivered order.

No row multiplication or order loss was detected in the validations performed.

Note that the item aggregation contains 98,666 orders because it was calculated across all order statuses. The master dataset correctly filters orders to delivered status before merging.

---

## 8. Current Development Status

| Stage | Status |
|---|---|
| Dataset acquisition | Completed |
| Initial data exploration | Completed |
| Primary key validation | Completed |
| Order status analysis | Completed |
| Foreign key validation | Completed |
| Order items aggregation | Completed |
| Master dataset construction | Completed |
| Missing value analysis on master dataset | Completed |
| Timestamp type validation | Completed |
| Timestamp chronology checks | Completed |
| Timestamp anomaly investigation and flag counts | Completed |
| Data cleaning | Pending |
| Target variable construction and validation | Completed |
| Prediction-time definition & feature availability audit | Completed |
| Feature engineering | Completed |
| Pre-modeling audit & feature refinement | Completed |
| Baseline ML model | Pending |
| Model evaluation | Pending |
| Model interpretation | Pending |
| AI Agent development | Pending |
| Knowledge Graph | Pending |
| API and frontend | Pending |

Do not mark pending tasks as completed without actual implementation and validation.

---

## 9. Latest Master Dataset Quality Findings

The five order timestamp columns were converted to datetime using `pd.to_datetime(..., errors="coerce")`.

### 9.1 Missing Values in `master_df`

The filtered master dataset contains 96,478 delivered orders.

| Timestamp Column | Missing Count | Missing Percentage |
|---|---:|---:|
| order_purchase_timestamp | 0 | 0.0000% |
| order_approved_at | 14 | 0.0145% |
| order_delivered_carrier_date | 2 | 0.0021% |
| order_delivered_customer_date | 8 | 0.0083% |
| order_estimated_delivery_date | 0 | 0.0000% |

These counts refer to the delivered-order master dataset, not the initial unfiltered `orders` table.

### 9.2 Timestamp Chronology Checks

The following pairwise chronology checks were executed:

| Check | Violations |
|---|---:|
| Approval before purchase | 0 |
| Carrier handover before approval | 1,350 |
| Customer delivery before carrier handover | 23 |

Comparisons return `False` for rows where either timestamp is `NaT`. These counts therefore describe rows where both timestamps were present and their order was inverted.

### 9.3 Anomaly Flags and Counts

| Flag / Condition | Count |
|---|---:|
| `anomaly_carrier_before_approval` | 1,350 |
| `anomaly_delivery_before_carrier` | 23 |
| `missing_approval` | 14 |
| `missing_carrier` | 2 |
| `missing_delivery` | 8 |
| Unique orders with at least one timestamp chronology anomaly | 1,373 |

The 1,373 figure is the union of the two chronology-anomaly conditions. It is not the sum of the missing-value counts.

### 9.4 Preprocessing Decisions

1. Preserve the original timestamp values.
2. Do not automatically delete all 1,373 chronology-anomaly orders.
3. Do not arbitrarily impute or modify timestamps to force a valid chronology.
4. Keep missing approval and carrier timestamps for now; evaluate them against the eventual prediction-time feature set.
5. The 8 orders missing `order_delivered_customer_date` cannot provide the actual delivery-duration target and must be excluded from regression target training unless a defensible alternative target is established.
6. Evaluate whether chronology anomalies affect each target separately. An inverted carrier/approval timestamp does not automatically invalidate purchase-to-delivery duration.
7. Anomaly and missingness flags are for data-quality analysis. Do not automatically use them as model features because they may encode information unavailable at prediction time or create leakage.

The root cause of timestamp inconsistencies has not been established. Do not attribute them to a specific system or recording process without evidence.

---

## 10. Completed Target Variable Construction and Validation

Target variables were constructed and validated in `notebooks/03_data_preprocessing.ipynb` and stored in a separate `targets_df` (96,478 rows, 3 columns, keyed by unique `order_id`) to keep targets isolated from predictive features while preserving all original timestamp columns in `master_df`.

### 10.1 Target Definitions

- **Task A (Regression):** `delivery_duration_days = (order_delivered_customer_date - order_purchase_timestamp).dt.total_seconds() / 86400` (`float64`)
- **Task B (Binary Classification):** `is_late` (`Int64` nullable integer): `1` when `order_delivered_customer_date > order_estimated_delivery_date`, `0` when `<=`, and `pd.NA` when either timestamp is missing.

### 10.2 Actual Validation Results

| Check | Result |
|---|---:|
| Total delivered orders | 96,478 |
| Valid `delivery_duration_days` / `is_late` | 96,470 |
| Missing `delivery_duration_days` / `is_late` | 8 (0.0083%) — exact match with `missing_delivery` |
| Negative delivery durations (`< 0`) | 0 |
| Zero delivery durations (`== 0`) | 0 |
| `delivery_duration_days` min / median / mean / max | 0.5334 / 10.2175 / 12.5582 / 209.6286 days |
| `delivery_duration_days` std / skewness | 9.5462 days / 3.8334 |
| `delivery_duration_days` 1% / 25% / 75% / 95% / 99% | 1.8252 / 6.7662 / 15.7202 / 29.2740 / 46.0503 days |
| IQR upper fence (`Q3 + 1.5*IQR` = 29.1512 days) | 4,896 orders (5.08%) |
| Extreme IQR fence (`Q3 + 3.0*IQR` = 42.5821 days) | 1,370 orders (1.42%) |
| Duration `> 60` / `> 90` / `> 120` / `> 180` days | 306 / 77 / 43 / 14 orders |
| `is_late == 0` (on-time, valid labels only) | 88,644 (91.8876%) |
| `is_late == 1` (late, valid labels only) | 7,826 (8.1124%) |
| `order_estimated_delivery_date` at `00:00:00` | 96,478 / 96,478 |
| Delivered on estimated calendar date but marked `is_late == 1` | 1,292 |

### 10.3 Target Validity vs Timestamp Anomalies

| Flag / Group | Total | Missing Target | Neg/Zero Dur | Median (days) | Mean (days) | Max (days) | Late % (valid) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `anomaly_carrier_before_approval` | 1,350 | 0 | 0 / 0 | 7.1691 | 8.4101 | 77.7311 | 2.4444% (33) |
| `anomaly_delivery_before_carrier` | 23 | 0 | 0 / 0 | 5.2523 | 6.8446 | 18.5378 | 0.0000% (0) |
| `missing_approval` | 14 | 0 | 0 / 0 | 12.5675 | 13.3211 | 18.6112 | 0.0000% (0) |
| `missing_carrier` | 2 | 1 | 0 / 0 | 52.4527 | 52.4527 | 52.4527 | 100.0000% (1) |
| `missing_delivery` | 8 | 8 | 0 / 0 | NaN | NaN | NaN | NaN |
| `has_timestamp_anomaly` | 1,373 | 0 | 0 / 0 | 7.1186 | 8.3839 | 77.7311 | 2.4035% (33) |
| `clean_no_anomaly_or_missing` | 95,082 | 0 | 0 / 0 | 10.2710 | 12.6180 | 209.6286 | 8.1950% (7,792) |

### 10.4 Observations Requiring Further Investigation

1. **Midnight estimated delivery timestamps:** All 96,478 `order_estimated_delivery_date` values are `00:00:00`, so strict `>` marks 1,292 orders delivered on the estimated calendar date itself as late.
2. **Clustered extreme delivery date:** 8 of the 10 longest delivery durations (187.74–209.63 days) share the delivery date `2017-09-19` (14:00–17:14).
3. **Different duration/late profiles in anomalous rows:** Orders with `has_timestamp_anomaly` (1,373) have shorter median duration (7.12 vs 10.27 days) and lower late rate (2.40% vs 8.20%) than clean orders; decide on sensitivity testing / inclusion policy before final modeling.
4. **Immediate next step:** Define the prediction timestamp and audit feature availability across raw tables (orders, order_items, customers, sellers, products, geolocation, payments, translation) to prevent data leakage before feature engineering and baseline model training.

---

---

## 10. Machine Learning Problem Definition

The initial ML development should focus on two tasks.

### Task A: Delivery Duration Prediction

**Problem Type:** Regression.

Potential target:

```python
delivery_duration_days = (
    order_delivered_customer_date
    - order_purchase_timestamp
).dt.total_seconds() / 86400
```

The model should estimate historical order delivery duration.

Potential evaluation metrics:

- MAE
- RMSE
- R²

### Task B: Late Delivery Prediction

**Problem Type:** Binary Classification.

Potential target:

```python
is_late = (
    order_delivered_customer_date
    > order_estimated_delivery_date
).astype(int)
```

Potential evaluation metrics:

- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion Matrix

Class imbalance must be examined before selecting the final evaluation strategy.

### Important Leakage Warning

The model must only use information available at the prediction time.

For example:

- A prediction made at order placement cannot use carrier handover timestamps.
- A prediction made after dispatch may use information available at dispatch.
- Actual delivery timestamps must never be included as input features when predicting delivery outcomes.
- Post-delivery review information must not be used to predict delivery outcomes.

Clearly define the prediction timestamp before selecting features.

Also, because the initial dataset contains delivered orders for the master dataset, the late-delivery classifier only learns from delivered orders. It does not represent a model for canceled, unavailable, or otherwise failed deliveries.

Do not claim failed-delivery prediction until an appropriate target and training population have been defined.

---

## 11. Proposed Technology Stack

Use technologies incrementally.

| Layer | Technology |
|---|---|
| Data Processing | Python, Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost or LightGBM |
| Explainability | SHAP |
| AI Agent | LangGraph |
| LLM | Gemini or Hugging Face models |
| Knowledge Graph | Neo4j |
| Backend | FastAPI |
| Database | PostgreSQL |
| Frontend | Next.js, TypeScript |
| Deployment | Docker |

Do not introduce all technologies simultaneously.

Prioritize reliable data processing, baseline ML, evaluation, and explainability before building the agent layer.

---

## 12. Mandatory Rules for the AI Agent Continuing This Project

These rules are mandatory.

### A. No Hallucination

1. Never invent dataset statistics, model results, accuracy, metrics, or validation outputs.
2. Never claim code has been executed unless execution results are actually available.
3. Never assume a file, directory, CSV column, package, or function exists without evidence.
4. Never fabricate dataset properties or relationships.
5. Never present hypothetical results as actual experimental results.
6. If information is missing, explicitly state that it has not been verified.

### B. Evidence-Based Development

For every development stage:

1. Explain the purpose of the step.
2. Provide code that matches the current project structure and existing variable names.
3. Explain what the code does.
4. Define expected validation checks without inventing actual results.
5. Wait for actual execution output before interpreting results.
6. If an error occurs, diagnose it using the real error message.

### C. Prevent Data Leakage

1. Define the prediction timestamp before feature engineering.
2. Separate training features from target variables.
3. Do not use information unavailable at prediction time.
4. Use an appropriate temporal or group-aware validation strategy when justified.
5. Fit preprocessing transformations only on training data.
6. Keep the test set isolated until final evaluation.

### D. Engineering Quality

1. Prefer reproducible implementations.
2. Avoid unnecessary dependencies.
3. Avoid unnecessary complexity.
4. Use modular, reusable Python code.
5. Add validation and tests where appropriate.
6. Document assumptions and limitations.
7. Preserve previously validated results unless new evidence invalidates them.

### E. Development Workflow

Work sequentially, one stage at a time.

Do not skip data validation and jump directly into model training.

Do not provide several unrelated implementation stages at once.

When the user provides execution output:

1. Interpret the actual output.
2. Identify whether validation passed or failed.
3. Explain relevant findings.
4. Determine the next logical development step.
5. Provide the next implementation code.

---

## 13. Current Project Position

The project has completed initial data exploration, key validation, order-item aggregation, master dataset construction, timestamp conversion, timestamp anomaly analysis, target variable construction and validation, **prediction-time definition & feature availability audit**, and **feature engineering** in `notebooks/04_feature_engineering.ipynb`.

### Completed Feature Engineering & Pre-Modeling Refinement (`notebooks/04_feature_engineering.ipynb`)

- **Selected prediction scenario:** Order placement / checkout (`order_purchase_timestamp`) — 0 missing values, aligns directly with `delivery_duration_days`, avoids exposure to post-checkout timestamp anomalies.
- **Primary engineered features:** **27** predictive features (**24** numeric, **3** categorical) across temporal (6), order (8), product (7), and geographic (6) groups.
- **Payment feature exclusion:** All **4** payment features (`primary_payment_type`, `payment_value_total`, `payment_installments_max`, `payment_count`) were **excluded** from the primary checkout baseline dataset (no event-level payment capture timestamps in Olist) and saved separately in `payment_features_alternative.csv` for ablation experiments.
- **Finalized `is_late` target (calendar-date primary):** Because all 96,478 `order_estimated_delivery_date` values are `00:00:00` midnight, `is_late` now uses `actual_delivery.dt.normalize() > estimated_delivery.dt.normalize()`:
  - `is_late` (calendar-date, PRIMARY): `6,534` late (`6.7731%`), `89,936` on-time (`93.2269%`), imbalance ratio `13.76 : 1`.
  - `is_late_timestamp` (alternative, retained for sensitivity): `7,826` late (`8.1124%`), `88,644` on-time (`91.8876%`), imbalance ratio `11.33 : 1`.
  - Changed labels: `1,292` (`1 -> 0`, `0` `0 -> 1`; `1.3393%` of valid orders, `16.51%` of timestamp-late).
- **Leakage audit:** 0 forbidden/post-event/payment columns in `features_eligible.csv`.
- **Geographic audit:** Haversine SP→RJ sanity check `360.75 km`. 1,000,163 raw rows → 31 removed outside Brazil bbox → 738,305 deduplicated → 19,011 unique median ZIP centroids. Missing: 265 customer coords, 217 seller coords, 477 `distance_km_mean` (`0.4944%`). All 23 same-ZIP orders have `0.00 km`; 0 single-seller `max != mean`; 1,275 multi-seller orders (`1,117` have `max > mean`); 0 orders with `max < mean`. Distance is approximate straight-line ZIP-prefix centroid distance, **not** actual shipping route distance.
- **Product category audit:** Deterministic selection by highest `price`, tie-broken by lowest `order_item_id` (`(order_id, order_item_id)` unique). 780 multi-category orders (`0.8085%`), 57 max-price ties across different categories, 1,537 delivered items missing raw category, 22 untranslated (raw Portuguese retained), 1,358 orders with primary category `"unknown"`.
- **Saved processed artifacts (CSV, under `data/processed/`):**
  - `features_eligible.csv`: `(96470, 28)` (`order_id` + 27 primary checkout predictive features)
  - `targets_eligible.csv`: `(96470, 4)` (`order_id`, `delivery_duration_days`, `is_late`, `is_late_timestamp`)
  - `payment_features_alternative.csv`: `(96470, 5)` (`order_id` + 4 conditional payment features for ablation)
  - Excluded 8 orders missing `order_delivered_customer_date`; retained all 1,373 chronology-anomaly orders for downstream sensitivity testing.
- **Immediate next task:** Design the train/validation/test split strategy (temporal or stratified) and build baseline ML models for Task A (regression) and Task B (classification). Fit imputation and encoding **only** on the training fold.