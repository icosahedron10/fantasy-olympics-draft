# GOALS

## North star
Build a Winter Olympics fantasy draft system with XGBoost prediction and portfolio optimization for medal-point forecasting and budget-constrained roster selection (max 10 countries, $100 budget).

## Status

**Track 1: Olympedia Data Pipeline** - COMPLETE (see PAST_GOALS.md)
**Track 2: Fantasy Draft Model** - COMPLETE (see PAST_GOALS.md)

## Current: Production Ready

The system is complete with two prediction approaches:

### Approach 1: Direct Points Prediction
- XGBoost regression predicting points directly
- Quantile regression for uncertainty (q=0.2, 0.5, 0.8)
- Hyperparameters tuned via time-series CV (see models/points_best_params.json)
- Commands: `train`, `predict`

### Approach 2: Placement-Based Prediction (Recommended)
- Predicts placement distributions (mean, std) and entry counts
- Monte Carlo simulation converts placements to points
- Better captures inherent randomness in Olympic results
- 84.5% calibration on 80% prediction intervals
- Hyperparameters tuned via time-series CV (see models/placement_*_best_params.json)
- Commands: `train-placement`, `predict-placement`

### Hyperparameter Tuning
- Time-series cross-validation respecting Olympics order (expanding window)
- Supports random search, grid search, and Optuna (Bayesian optimization)
- Tuned parameters: max_depth=3, learning_rate=0.05-0.1, n_estimators=50-150, min_child_weight=5
- Key finding: models benefit from regularization due to limited training data (8 Olympics)
- Commands: `tune --model placement`, `tune --model points`

## Usage

```bash
# Hyperparameter tuning (optional, models already tuned)
python -m fantasy_olympics.cli tune --model placement --iterations 50
python -m fantasy_olympics.cli tune --model points --method random --iterations 50

# Placement-based workflow (recommended)
python -m fantasy_olympics.cli train-placement
python -m fantasy_olympics.cli predict-placement --year 2026 --monte-carlo 10000
python -m fantasy_olympics.cli draft --predictions predictions/placement_country_predictions.parquet

# Direct points workflow
python -m fantasy_olympics.cli train --quantiles 0.2,0.5,0.8
python -m fantasy_olympics.cli predict --year 2026
python -m fantasy_olympics.cli draft
```

## Future Enhancements (Optional)

- Event-level predictions (vs category-level)
- Athlete-level modeling for individual sports
- Real-time odds integration
- Web interface for draft day
