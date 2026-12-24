# SupplyChainIQ

**AI-Powered Supply Chain Intelligence & Logistics Analytics**

SupplyChainIQ is a data-driven project designed to analyze e-commerce logistics operations, investigate delivery performance, and establish a rigorous, leakage-aware foundation for predictive supply chain intelligence.

The repository currently implements the foundational data and feature pipeline:

- Historical e-commerce logistics data analysis
- Data quality assessment and primary/foreign key validation
- Order-level master dataset construction and timestamp anomaly analysis
- Delivery duration regression target engineering (`delivery_duration_days`)
- Late delivery binary classification target engineering (`is_late` and `is_late_timestamp`)
- Geospatial ZIP-prefix cleaning and Haversine distance feature engineering
- Leakage-audited, order-level predictive feature and target dataset preparation

> **Project Status:** Completed through **Feature Engineering** and **Pre-Modeling Audit**. Model training, evaluation, SHAP explainability, AI agents, knowledge graphs, and API/frontend deployment have **not** been implemented yet.

---

## Dataset

**Brazilian E-Commerce Public Dataset by Olist**  
Kaggle URL: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

This dataset contains historical Brazilian e-commerce transactions and associated logistics records. This project does **not** own or redistribute the dataset.

To reproduce the workflow, download the dataset from Kaggle and place the following 9 CSV files inside `data/raw/`:

- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_customers_dataset.csv`
- `olist_sellers_dataset.csv`
- `olist_products_dataset.csv`
- `olist_geolocation_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_order_reviews_dataset.csv`
- `product_category_name_translation.csv`

---

## Project Objectives

1. Analyze historical delivery performance across Brazilian e-commerce orders.
2. Estimate order delivery duration (`delivery_duration_days`).
3. Identify orders at risk of late delivery (`is_late`).
4. Understand relationships between order characteristics, product attributes, and approximate geographic distance.
5. Establish a clean, leakage-aware foundation for explainable predictive models.
6. Build an AI-assisted logistics intelligence system in future stages.

Items 1, 4 (data preparation), and 5 are implemented through the feature engineering stage. Predictive modeling and AI agent capabilities remain future work.

---

## Current Project Progress

| Stage | Status |
|---|---|
| Dataset Collection and Inspection | Completed |
| Exploratory Data Analysis | Completed |
| Data Quality Validation | Completed |
| Relationship Analysis | Completed |
| Data Preprocessing | Completed |
| Target Engineering | Completed |
| Feature Engineering | Completed |
| Baseline Regression Modeling | Not Started |
| Baseline Classification Modeling | Not Started |
| Model Optimization | Not Started |
| Model Explainability (SHAP) | Not Started |
| AI Logistics Agent | Planned |
| Logistics Knowledge Graph | Planned |
| API and Application Development | Planned |

---

## Repository Structure

```text
supply-chain-iq/
├── data/
│   ├── raw/                  # Downloaded Olist CSV files (git-ignored)
│   ├── processed/            # Generated feature & target CSVs (git-ignored)
│   └── external/             # Reserved for external datasets (git-ignored)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_relationship_analysis.ipynb
│   ├── 03_data_preprocessing.ipynb
│   └── 04_feature_engineering.ipynb
├── src/
│   ├── data/                 # Placeholder for reusable data modules
│   ├── features/             # Placeholder for reusable feature modules
│   ├── models/               # Placeholder for training modules
│   └── evaluation/           # Placeholder for evaluation modules
├── models/                   # Reserved for saved model artifacts (git-ignored)
├── app/                      # Reserved for future API/application code
├── tests/                    # Reserved for unit and integration tests
├── AGENTS.MD                 # Project development handover and rules
├── GEMINI.MD                 # Delegates to AGENTS.md
├── requirements.txt          # Verified Python dependencies
├── README.md                 # Project documentation
└── .gitignore                # Git ignore configuration
```

---

## Data Exploration and Validation

### Raw Dataset Dimensions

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

### Key Validation Steps Performed

- **Primary key uniqueness:** Verified unique keys for `orders` (`order_id`), `customers` (`customer_id`), `sellers` (`seller_id`), and `products` (`product_id`).
- **Foreign key integrity:** Confirmed 0 unmatched records for `orders -> customers`, `order_items -> orders`, `order_items -> products`, and `order_items -> sellers`.
- **Order-level aggregation:** Aggregated `olist_order_items_dataset.csv` (112,650 rows, 98,666 unique orders) to one row per `order_id` before merging to prevent row multiplication.
- **Delivered-order master dataset:** Filtered to `order_status == "delivered"` (**96,478** delivered orders), merged with customer and aggregated item tables — **96,478 rows**, **96,478 unique `order_id` values**, 0 duplicates.
- **Missing timestamp inspection (delivered orders):** `order_purchase_timestamp` (0), `order_approved_at` (14), `order_delivered_carrier_date` (2), `order_delivered_customer_date` (8), `order_estimated_delivery_date` (0).

---

## Timestamp Anomaly Analysis

All five order timestamp columns were converted to datetime and checked pairwise for chronological consistency:

| Condition | Count |
|---|---:|
| `approval_before_purchase` | 0 |
| `carrier_before_approval` | 1,350 |
| `delivery_before_carrier` | 23 |
| Unique orders with timestamp anomalies | 1,373 |

**Methodology:**
- Original timestamp values were preserved without modification.
- No arbitrary timestamp corrections were applied.
- Anomalous records were retained for downstream sensitivity analysis rather than deleted.
- Timestamp anomaly and missingness flags are used only for data-quality auditing and are **excluded** from predictive features to prevent data leakage.

---

## Target Engineering

Targets were constructed and validated in `notebooks/03_data_preprocessing.ipynb`, finalized in `notebooks/04_feature_engineering.ipynb`, and stored separately from predictive features.

### Regression Target: `delivery_duration_days`

```python
delivery_duration_days = (
    order_delivered_customer_date
    - order_purchase_timestamp
).dt.total_seconds() / 86400
```

| Metric | Value |
|---|---:|
| Valid observations | 96,470 |
| Missing targets | 8 (0.0083%) |
| Negative / zero durations | 0 / 0 |
| Mean | 12.5582 days |
| Median | 10.2175 days |
| Minimum | 0.5334 days |
| Maximum | 209.6286 days |

### Classification Target: `is_late`

**Primary definition (calendar-date comparison):**

```python
actual_delivery.dt.normalize() > estimated_delivery.dt.normalize()
```

| Class | Count | Percentage |
|---|---:|---:|
| On-time (`0`) | 89,936 | 93.2269% |
| Late (`1`) | 6,534 | 6.7731% |
| Total (valid) | 96,470 | 100.0000% |

- **Why calendar-date is primary:** All 96,478 `order_estimated_delivery_date` values are stored at exact midnight (`00:00:00`), representing a promised calendar delivery date rather than a midnight deadline.
- **Alternative definition preserved:** `is_late_timestamp` (`actual_delivery > estimated_delivery`, which labels **7,826** orders / **8.1124%** as late — a difference of **1,292** same-day deliveries) is retained in `targets_eligible.csv` for sensitivity analysis.
- Missing delivery timestamps remain `pd.NA` (excluded from the 96,470 eligible rows) and are never silently converted to `0`.

---

## Feature Engineering

### Selected Prediction Scenario

**Scenario 1 — Order Placement / Checkout (`order_purchase_timestamp`)**

Chosen because it has 0 missing timestamps across all 96,478 delivered orders, aligns directly with `delivery_duration_days`, avoids exposure to post-checkout timestamp anomalies, and represents the highest-value point for upfront ETA and delivery-risk scoring.

### Primary Predictive Features (27 Features: 24 Numeric, 3 Categorical)

1. **Temporal Features (6)**
   - `purchase_hour`, `purchase_dayofweek`, `purchase_day`, `purchase_month`, `purchase_year`, `is_weekend`
2. **Order Features (8)**
   - `total_items`, `total_price`, `total_freight`, `avg_item_price`, `avg_freight_per_item`, `freight_to_price_ratio`, `unique_products`, `unique_sellers`
3. **Product Features (7)**
   - `primary_product_category`, `total_weight_g`, `max_item_weight_g`, `total_volume_cm3`, `max_item_volume_cm3`, `missing_or_nonpos_weight_items`, `missing_product_dimensions_flag`
   - Primary category is selected deterministically by highest item `price`, tie-broken by lowest `order_item_id`. Missing categories map to `"unknown"`; untranslated categories retain their raw Portuguese name.
4. **Geographic Features (6)**
   - `customer_state`, `primary_seller_state`, `is_same_state`, `distance_km_mean`, `distance_km_max`, `missing_geo_distance_flag`

### Generated Processed Datasets (`data/processed/`)

| File | Shape | Description |
|---|---:|---|
| `features_eligible.csv` | 96,470 × 28 | `order_id` reference key + 27 primary checkout-time predictive features |
| `targets_eligible.csv` | 96,470 × 4 | `order_id`, `delivery_duration_days`, `is_late`, `is_late_timestamp` |
| `payment_features_alternative.csv` | 96,470 × 5 | `order_id` + 4 excluded conditional payment features for ablation analysis |

All three files are sorted by `order_id` with verified 1-to-1 row alignment and zero duplicate keys.

---

## Geographic Feature Engineering

- Raw `olist_geolocation_dataset.csv`: **1,000,163** rows → **31** removed outside Brazil bounding box (`lat ∈ [-34.0, 6.0]`, `lng ∈ [-74.5, -28.8]`) → **738,305** deduplicated rows → **19,011** unique median ZIP-prefix centroids.
- **Distance formula:** Haversine great-circle distance using mean Earth radius `6,371.0088 km` (sanity check: São Paulo → Rio de Janeiro = `360.75 km`).
- **Valid order-level distances (`distance_km_mean`):** **96,001 / 96,478** delivered orders (**477** missing, `0.4944%`).
- **Distribution:** min `0.00 km` (23 same-ZIP orders) | median `433.87 km` | mean `600.45 km` | max `3,398.55 km`.

> **Important Limitation:** These values are approximate **straight-line great-circle distances** between ZIP-prefix centroids. They are **not** actual road distances, shipping-route distances, or courier GPS trajectories.

---

## Data Leakage Prevention

| Excluded Feature(s) | Reason for Exclusion |
|---|---|
| `order_approved_at` | Unavailable at checkout |
| `order_delivered_carrier_date` | Post-checkout dispatch timestamp |
| `order_delivered_customer_date` | Target-defining actual outcome |
| `order_estimated_delivery_date` | Target-defining for `is_late` and Olist's own estimate |
| `shipping_limit_date` | Checkout-time availability not verified (126 items precede `order_approved_at`) |
| `order_reviews` (all 7 columns) | Post-delivery customer review data |
| Timestamp anomaly / missingness flags | Derived from post-checkout timestamps |
| Identifiers (`order_id`, `customer_id`, `seller_id`, `product_id`, etc.) | Reference/join keys only, not predictive inputs |
| Payment features (`primary_payment_type`, `payment_value_total`, `payment_installments_max`, `payment_count`) | Excluded from primary checkout baseline because Olist lacks event-level payment capture timestamps; saved separately for ablation |

Numeric `NaN` values remain in `features_eligible.csv`. Imputers, encoders, and scalers **must** be fitted exclusively on training folds during modeling to avoid data leakage.

---

## Important Dataset Limitations

1. The dataset is historical, not a live logistics data stream.
2. It does not contain live courier GPS trajectories.
3. The current modeling population contains delivered orders only.
4. Failed-delivery prediction cannot be trained reliably using a delivered-order-only population.
5. Geospatial distance is approximate straight-line centroid distance, not actual transport distance.
6. Historical delivery patterns may not reflect current logistics conditions.
7. Some records contain timestamp chronology anomalies (1,373 orders), missing values, and clustered extreme delivery dates (8 of the 10 longest deliveries share delivery date `2017-09-19`).
8. The dataset covers Brazilian e-commerce and findings should not automatically be generalized to other markets.

---

## Installation and Setup

```powershell
git clone <repository-url>
cd supply-chain-iq

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

1. Download the **Brazilian E-Commerce Public Dataset by Olist** from https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce.
2. Extract all 9 CSV files into `data/raw/`.
3. Open the notebooks using VS Code (Jupyter extension) with the `.venv` kernel (`ipykernel`). To launch a browser-based Jupyter server instead, optionally install `jupyterlab` separately.

---

## How to Reproduce the Current Workflow

Run the notebooks in order (each expects the raw CSV files under `data/raw/`):

1. `notebooks/01_data_exploration.ipynb` — Inspect raw CSV schemas, shapes, and missing values.
2. `notebooks/02_relationship_analysis.ipynb` — Validate primary key uniqueness and foreign key relationships.
3. `notebooks/03_data_preprocessing.ipynb` — Construct the delivered-order master dataset, check timestamp chronology/anomalies, and validate target distributions.
4. `notebooks/04_feature_engineering.ipynb` — Standalone, reproducible pipeline that audits feature availability, finalizes `is_late`, engineers the 27 primary features, runs data quality checks, and writes:
   - `data/processed/features_eligible.csv`
   - `data/processed/targets_eligible.csv`
   - `data/processed/payment_features_alternative.csv`

`04_feature_engineering.ipynb` resolves the project root dynamically, so it can be executed either from the repository root or from `notebooks/`.

---

## Technology Stack

### Currently Used
- **Python** (verified environment: Python `3.15.3`)
- **Pandas** (`3.1.2`)
- **NumPy** (`2.5.5`)
- **ipykernel** (`7.4.0`, Jupyter kernel execution)

### Planned Technologies (Not Yet Implemented)
- Scikit-learn
- XGBoost or LightGBM
- SHAP
- LangGraph
- Gemini or Hugging Face models
- Neo4j
- FastAPI
- PostgreSQL
- Next.js / TypeScript
- Docker

---

## Future Development Roadmap

1. Train/validation/test split design with temporal validation.
2. Regression baseline using Linear Regression.
3. Classification baseline using Logistic Regression.
4. Model evaluation and comparison (including sensitivity checks on timestamp anomalies and `is_late_timestamp`).
5. Advanced gradient-boosted models (e.g., XGBoost or LightGBM).
6. Model explainability using SHAP.
7. AI-assisted logistics issue diagnosis.
8. Logistics knowledge graph.
9. API and application development.

---

## License and Attribution

No project license has been specified yet.

The underlying dataset (**Brazilian E-Commerce Public Dataset by Olist**) is provided by Olist via Kaggle:  
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

All rights to the raw dataset remain with its original publishers.
