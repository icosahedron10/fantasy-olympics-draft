# STATE

## Repo snapshot
- **Branch**: agent/auto (base: main)
- **Last verified**: 2026-02-04 (hyperparameter tuning added)

## Current status

**Track 1: Olympedia Data Pipeline** - COMPLETE
**Track 2: Fantasy Draft Model** - COMPLETE (10/10 goals)

## Dataset (Track 1 output)

| Metric | Value |
|--------|-------|
| File | `data_final/olympedia_winter_1994_2022_event_noc_placements.parquet` |
| Records | 25,649 |
| Olympics | 8 (1994-2022) |
| Sports | 15 |
| Events | 145 |
| NOCs | 117 |
| Medals | 2,061 |

## Key files

**Data Pipeline (src/):**
- fetch_indexes.py, parse_indexes.py - Edition index handling
- fetch_events.py, parse_events.py - Event result handling
- build_dataset.py - Canonical dataset generation

**Fantasy Model (fantasy_olympics/):**
- data.py, features.py - Data loading and feature engineering
- predictor.py, placement_predictor.py - XGBoost predictors (tuned)
- optimizer.py, backtester.py - Portfolio optimization and validation
- tuning.py - Hyperparameter tuning with time-series CV
- cli.py - Command-line interface

**Config:** config.yml (8 edition IDs, 4.0s rate limit)

## Tests

All 13 tests passing (TestData, TestFeatureEngineer, TestPredictor, TestOptimizer, TestBacktester)

## Recent changes

- Extended dataset from 6 to 8 Olympics (added 1994, 1998)
- 686 event pages fetched/parsed (was 557)
- Cleaned up GOALS.md, created PAST_GOALS.md archive
- Created category taxonomy: 5 categories (Alpine, Nordic, Skating, Sliding, Team)
- Built medal data pipeline: events.csv, costs.csv (29 countries)
- Aggregated medal panel: 1,400 rows (8 years × 35 NOCs × 5 categories)
- Engineered 33 predictive features with lags, trends, and context
- Trained XGBoost model: R²=0.696, top feature is points_roll3_sum (25% gain)
- Implemented quantile regression (q=0.2, 0.5, 0.8) for uncertainty estimates
- Built portfolio optimizer with 5 risk-aware strategies (refactored to two-phase greedy fill)
- Implemented backtesting with baseline comparisons
- Created integrated CLI (fantasy_olympics.cli)
- Placement-based prediction approach
  - Predicts placement distributions (mean, std) instead of points
  - Monte Carlo converts placements to points, capturing inherent randomness
  - Backtest shows 84.5% calibration on 80% prediction intervals
- **NEW: Hyperparameter tuning (tuning.py)**
  - Time-series CV respecting Olympics chronology (expanding window, 5 folds)
  - Supports random search, grid search, and Optuna (Bayesian optimization)
  - Tuned both placement and points predictors
  - Key finding: models benefit from regularization (max_depth=3, min_child_weight=5)
  - Placement model CV RMSE: 9.13, Points model CV RMSE: 3.75
- **Optimizer refactor**: `_greedy_fill()` two-phase selection for all risk-aware strategies
  - Phase 1: paid countries by metric/cost until budget exhausted
  - Phase 2: free countries by metric until roster is full (guarantees full rosters)
  - Removed unused `scipy.optimize.linprog` import

## Deliverables

**Models (models/):**
- placement_mean.json, placement_std.json, entry_count.json - Placement predictor models
- xgb_points.json - Point estimate model
- xgb_quantile_20.json, xgb_quantile_50.json, xgb_quantile_80.json - Quantile models
- placement_placement_mean_best_params.json - Tuned placement hyperparameters
- points_best_params.json - Tuned points hyperparameters
- *_results.csv - Tuning search results

**Predictions (predictions/):**
- category_point_distributions.parquet - Per (noc, category) predictions with uncertainty
- country_values.parquet - Aggregated country totals
- roster_best_ev.json - Max expected value roster
- roster_risk_averse.json - Conservative roster
- roster_frequencies.csv - Monte Carlo selection frequencies
- backtest_results.csv, baseline_comparison.csv - Validation results

## CLI Usage

```bash
# Hyperparameter tuning (optional - models already tuned)
python -m fantasy_olympics.cli tune --model placement --iterations 50
python -m fantasy_olympics.cli tune --model points --method optuna --iterations 100

# Placement-based approach (recommended)
python -m fantasy_olympics.cli train-placement
python -m fantasy_olympics.cli predict-placement --year 2026 --monte-carlo 10000

# Direct-points approach
python -m fantasy_olympics.cli train --quantiles 0.2,0.5,0.8
python -m fantasy_olympics.cli predict --year 2026

# Common commands
python -m fantasy_olympics.cli draft --monte-carlo 1000
python -m fantasy_olympics.cli backtest
```
