# Winter Olympics Fantasy Draft System

A comprehensive fantasy draft optimization system for Winter Olympics that predicts medal-based fantasy points and selects optimal team rosters under budget constraints.

## Features

- **XGBoost Predictions**: Predicts fantasy points at (year, country, category) level using lagged historical features from the last 6 Winter Olympics
- **Fantasy Scoring**: 3 points for Gold, 2 for Silver, 1 for Bronze
- **Budget-Constrained Optimization**: Selects best roster with ≤10 countries and ≤$100 budget
- **Monte Carlo Sampling**: Generates stochastic roster options through simulation
- **Risk-Aware Portfolios**: Multiple strategies including max return, max Sharpe ratio, conservative, aggressive, and minimum variance
- **Full Backtesting**: Validates model performance on historical Olympics data

## Installation

```bash
pip install -r requirements.txt
```

Or install in development mode:

```bash
pip install -e .
```

## Quick Start

```python
from fantasy_olympics.data import load_historical_data, get_country_costs
from fantasy_olympics.predictor import OlympicsPredictor
from fantasy_olympics.optimizer import DraftOptimizer

# Load historical data (2002-2022)
df = load_historical_data()

# Train XGBoost model
predictor = OlympicsPredictor(lookback_olympics=6)
predictor.train(df)

# Predict 2026 Olympics
predictions = predictor.predict(df, target_year=2026)
country_totals = predictor.aggregate_to_country_totals(predictions)

# Optimize roster
country_costs = get_country_costs()
optimizer = DraftOptimizer(max_countries=10, max_budget=100)
roster = optimizer.optimize(country_totals, country_costs)

print(f"Optimal roster: {len(roster['selected_countries'])} countries")
print(f"Total cost: ${roster['total_cost']}")
print(f"Expected points: {roster['total_points']:.1f}")
```

## Example Usage

Run the complete example demonstrating all features:

```bash
python example.py
```

This will show:
1. Loading historical data
2. Training XGBoost model
3. Making predictions for 2026
4. Optimizing draft roster
5. Uncertainty estimation
6. Monte Carlo simulation
7. Risk-aware alternatives
8. Backtesting on historical data

## System Components

### 1. Data Module (`fantasy_olympics/data.py`)
- Historical Winter Olympics medal data (2002-2022)
- Country costs based on historical performance
- Fantasy point calculation (3/2/1 for Gold/Silver/Bronze)

### 2. Feature Engineering (`fantasy_olympics/features.py`)
- Lagged features from last 6 Olympics
- Rolling statistics (mean, max, min, std, trend)
- Country-level and category-level features
- Handles missing data for new country-category combinations

### 3. Predictor (`fantasy_olympics/predictor.py`)
- XGBoost regression model
- Predicts at (year, country, category) granularity
- Aggregates to country totals
- Uncertainty estimation via Monte Carlo simulation
- Feature importance analysis

### 4. Optimizer (`fantasy_olympics/optimizer.py`)
- Budget-constrained roster selection
- Greedy approximation algorithm
- Monte Carlo sampling for stochastic rosters
- Risk-aware portfolio strategies:
  - Maximum expected return
  - Maximum Sharpe ratio
  - Conservative (P25 optimization)
  - Aggressive (P75 optimization)
  - Minimum variance

### 5. Backtester (`fantasy_olympics/backtester.py`)
- Prediction accuracy on historical Olympics
- Optimizer performance evaluation
- Efficiency metrics (actual vs oracle performance)
- Comprehensive performance reports

## Running Tests

```bash
python -m pytest tests/ -v
```

Or using unittest:

```bash
python -m unittest tests/test_fantasy_olympics.py
```

## Model Performance

The XGBoost model uses:
- **Lagged features**: Medal counts from previous 1-6 Olympics
- **Rolling statistics**: Historical means, trends, and volatility
- **Contextual features**: Country and category performance patterns
- **Validation**: Train/validation split with RMSE and MAE metrics

## Optimization Constraints

- **Maximum countries**: 10
- **Maximum budget**: $100
- **Country costs**: Based on historical performance (Norway: $18, Germany: $15, USA: $14, etc.)
- **Objective**: Maximize expected fantasy points

## Monte Carlo Simulation

Generates 1,000+ roster samples to:
- Estimate distribution of outcomes
- Identify most reliable country selections
- Calculate Sharpe ratios (return/risk)
- Provide confidence intervals

## Risk-Aware Strategies

1. **Max Expected Return**: Standard optimization on mean predictions
2. **Max Sharpe Ratio**: Optimizes return per unit of risk
3. **Conservative**: Uses 25th percentile predictions (defensive)
4. **Aggressive**: Uses 75th percentile predictions (upside focus)
5. **Minimum Variance**: Reduces portfolio volatility

## Historical Data

Covers 6 Winter Olympics:
- 2002 Salt Lake City
- 2006 Turin
- 2010 Vancouver
- 2014 Sochi
- 2018 PyeongChang
- 2022 Beijing

## Future Work

- Add more detailed event-level data
- Incorporate athlete-level information
- Consider host country advantages
- Dynamic cost adjustments
- Real-time odds integration

## License

MIT License

## Contributing

Contributions welcome! Please open an issue or submit a pull request.
