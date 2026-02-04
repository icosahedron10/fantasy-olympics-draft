# Winter Olympics Fantasy Draft Model – V1 TODO

This document defines the complete Version 1 build plan for a Winter Olympics fantasy draft system. The goal is to predict medal-derived fantasy points at a (year, country, category) level, then construct an optimal, budget-constrained roster with stochastic alternatives.

---

## 0. Fixed Definitions and Rules

- **Fantasy scoring**:
  - `points = 3 * gold + 2 * silver + 1 * bronze`
- **Roster constraints**:
  - Maximum countries: `10`
  - Budget: `<= 100`
  - One slot per country
- **Draft mechanics**:
  - No sequential draft or blocking
  - Any country may be selected if constraints are satisfied
  - Full list of current country costs is known

---

## 1. Category Taxonomy

- Create a stable category mapping covering the last 6 Winter Olympics.
- Each medal event must map deterministically to exactly one category.
- Categories should be coarse enough to reduce sparsity, but fine enough to capture specialization.

Recommended initial categories (example):
- Alpine skiing
- Biathlon
- Bobsleigh
- Cross-country skiing
- Curling
- Figure skating
- Freestyle skiing
- Ice hockey
- Luge
- Nordic combined
- Short track speed skating
- Skeleton
- Ski jumping
- Snowboard
- Speed skating

Decisions:
- Men / women / mixed events are merged at the category level for V1.

Deliverable:
- `data/raw/category_map.csv`

---

## 2. Data Acquisition and Normalization

### 2.1 Source Data

- Collect event-level medal results for the **last 6 Winter Olympics**.
- Normalize all country identifiers to a single standard (NOC codes preferred).
- Resolve geopolitical edge cases (e.g., ROC, OAR) via a deterministic mapping table.

### 2.2 Canonical Tables

**Events table**
- `year`
- `sport`
- `discipline`
- `event`
- `gender`
- `noc`
- `medal` ∈ {Gold, Silver, Bronze}

**Costs table**
- `noc`
- `cost`

---

## 3. Panel Construction

- Join event results to category mapping.
- Aggregate medals per `(year, noc, category)`:
  - `gold_count`
  - `silver_count`
  - `bronze_count`
  - `points`
- Create a dense panel over all `(year, noc, category)` combinations.
- Fill missing observations with zeros.

Deliverable:
- `data/processed/panel.parquet`

---

## 4. Feature Engineering

All features must be computable using **only past Olympics** relative to the prediction year.

### 4.1 Lagged Target Features

For each `(year, noc, category)`:

- Lagged points:
  - `points_lag1`, `points_lag2`, `points_lag3`
- Lagged medal counts:
  - `gold_lag1..3`, `silver_lag1..3`, `bronze_lag1..3`
- Rolling aggregates:
  - `points_roll2_mean`, `points_roll3_mean`
  - `points_roll2_sum`, `points_roll3_sum`
- Trend features:
  - `points_trend_12 = points_lag1 - points_lag2`
  - `points_trend_23 = points_lag2 - points_lag3`
  - `points_accel = (points_lag1 - points_lag2) - (points_lag2 - points_lag3)`
- Participation indicators:
  - `nonzero_lag1`
  - `nonzero_roll3`

### 4.2 Country-Level Strength Features

- Compute country totals across categories per year:
  - `country_points_total`
- Lagged country totals:
  - `country_points_total_lag1..3`
- Category share features:
  - `category_share_lag1`
  - `category_share_roll3`

### 4.3 Category-Level Context

- Category totals per year:
  - `category_total_points`
- Lagged category totals:
  - `category_total_points_lag1..3`
- Optional:
  - Number of medal events per category per year

### 4.4 Host Indicator

- `is_host_country` for the prediction year

Deliverable:
- `data/processed/features.parquet`

---

## 5. Modeling (XGBoost)

### 5.1 Target

- Predict `points` per `(year, noc, category)`.
- Regression formulation.

### 5.2 Training / Validation Scheme

- Rolling-origin evaluation:
  - For each Olympics year `y` in the backtest window:
    - Train on all years `< y`
    - Validate on year `y`
- Strict time ordering to prevent leakage.

### 5.3 Model Configuration (V1 defaults)

- Objective: `reg:squarederror` (or `reg:pseudohubererror` if outliers dominate)
- Conservative hyperparameters:
  - `max_depth`: 3–5
  - `learning_rate`: 0.05–0.15
  - `subsample`: 0.7–1.0
  - `colsample_bytree`: 0.7–1.0
  - Strong L2 regularization
- Early stopping using time-based validation folds.

Deliverables:
- `models/xgb_points.json`
- Feature importance report

---

## 6. Uncertainty Estimation

Stochastic drafting requires outcome uncertainty.

### Option A (preferred): Quantile Regression

- Train separate XGBoost models for quantiles:
  - `q = 0.2`, `0.5`, `0.8`
- For each `(noc, category)` produce `p20`, `p50`, `p80` predictions.

### Option B: Residual Bootstrapping

- Fit mean model
- Compute residuals grouped by country strength tier
- Sample residuals and add to predictions
- Clamp predictions at zero

Deliverable:
- `predictions/category_point_distributions.parquet`

---

## 7. Country-Level Aggregation

- Aggregate category predictions into country totals:
  - `country_mean_points`
  - `country_p20_points`, `country_p50_points`, `country_p80_points`
- For Monte Carlo:
  - Sample at category level, then sum to country level

Deliverable:
- `predictions/country_values.parquet`

---

## 8. Portfolio Optimization

### 8.1 Deterministic Optimization

Solve:

- Maximize: `sum(mean_points[c] * x[c])`
- Subject to:
  - `sum(cost[c] * x[c]) <= 100`
  - `sum(x[c]) <= 10`
  - `x[c] ∈ {0,1}`

Use ILP (PuLP / OR-Tools) or DP knapsack with cardinality constraint.

### 8.2 Stochastic Roster Generation

- Monte Carlo simulation (e.g., 1,000 runs):
  - Sample country outcomes
  - Solve optimizer
  - Store resulting rosters

Outputs:
- Selection frequency per country
- Best mean-score roster
- Risk-averse roster (maximize p20 or similar)

Deliverables:
- `outputs/roster_best_ev.json`
- `outputs/roster_risk_averse.json`
- `outputs/roster_frequencies.csv`

---

## 9. Backtesting

- For each Olympics year in the last 6:
  - Train on earlier years
  - Predict held-out year
  - Optimize roster
  - Score using actual medals

Baselines:
- Lag-1 points under constraints
- Rolling-mean points under constraints
- Greedy value-per-cost heuristic

Metrics:
- Mean and median roster score
- 20th percentile score
- Regret vs hindsight-optimal roster

Deliverables:
- `reports/backtest_results.csv`
- `reports/baseline_comparison.csv`

---

## 10. Program Structure

```
src/
  data/
    ingest.py
    build_panel.py
  features/
    build_features.py
  model/
    train.py
    predict.py
  optimize/
    knapsack.py
    monte_carlo.py
  backtest/
    run_backtest.py
  cli.py
```

Data directories:
- `data/raw/`
- `data/processed/`
- `models/`
- `predictions/`
- `outputs/`
- `reports/`

---

## 11. CLI Commands (V1)

- `python -m src.cli ingest`
- `python -m src.cli build-panel`
- `python -m src.cli build-features`
- `python -m src.cli train`
- `python -m src.cli draft --costs costs.csv --k 1000`
- `python -m src.cli backtest`

---

## 12. Acceptance Criteria

- End-to-end pipeline runs without leakage.
- Deterministic and stochastic rosters produced under constraints.
- Monte Carlo frequencies clearly identify core vs flex countries.
- Backtest demonstrates non-trivial lift over baselines.

---

## 13. Documented V1 Limitations

- Only 6 Olympics → high variance estimates.
- Sparse country–category panel with many zeros.
- Category mapping quality strongly affects results.
- Historical cost approximation may limit backtest realism.

---

**End of V1 TODO**

