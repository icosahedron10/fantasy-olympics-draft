# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Winter Olympics fantasy draft optimization system that predicts medal-based fantasy points and selects optimal team rosters under budget constraints. Uses XGBoost for predictions and greedy optimization for roster selection.

## Coding Philosophy

- Favor explicit, readable code that resists ambiguity. Use descriptive, unabbreviated identifiers unless a domain standard (HTML, JSON) makes abbreviation clearer.
- Structure programs so intent is visible before execution. Use section-level comments to explain what a block is about to do, not line-by-line narration.
- Design for reproducibility and inspectability end to end: clear inputs, deterministic transformations, auditable artifacts.
- Prefer scaffolding and automation over clever shortcuts. Optimize for workflows that scale and remain understandable after long gaps in attention.
- Code should read like a system you can reason about deliberately, not a sequence of local tricks that only make sense in the moment.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .

# Run full workflow demonstration
python example.py

# Run tests
python -m pytest tests/ -v

# Run single test
python -m pytest tests/test_fantasy_olympics.py::TestPredictor::test_train -v

# Activate virtual environment (if using .claude environment)
source .claude/claude_env.sh
```

## Architecture

The system follows a modular pipeline architecture with five core components:

```
Data → Features → Predictor → Optimizer → Backtester
```

### Core Modules (`fantasy_olympics/`)

- **data.py**: Historical Winter Olympics data (2002-2022), fantasy scoring (Gold=3, Silver=2, Bronze=1), country costs ($3-$18 based on performance)

- **features.py**: `FeatureEngineer` creates lagged features from last 6 Olympics including rolling statistics, country-level, and category-level aggregations

- **predictor.py**: `OlympicsPredictor` uses XGBoost to predict at (year, country, category) granularity, then aggregates to country totals. Supports uncertainty estimation via Monte Carlo simulation with percentiles (P25, P50, P75)

- **optimizer.py**: `DraftOptimizer` uses greedy value-per-dollar selection with constraints (max 10 countries, $100 budget). Provides 5 risk-aware strategies: Max Expected Return, Max Sharpe Ratio, Conservative (P25), Aggressive (P75), Minimum Variance

- **backtester.py**: `Backtester` validates predictions and optimizer performance on historical Olympics

### Key Constants (optimizer.py)
- `EPSILON = 0.01` - Prevents division by zero in Sharpe ratio
- `RISK_PENALTY = 0.5` - Risk adjustment for minimum variance strategy

## Dependencies

Python 3.8+ with: numpy, pandas, scikit-learn, xgboost, scipy
