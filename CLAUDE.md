# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Winter Olympics fantasy draft optimization system.

**Track 1: Olympedia Data Pipeline** - COMPLETE
- Canonical dataset: `data_final/olympedia_winter_1994_2022_event_noc_placements.parquet`
- 25,649 records | 8 Olympics (1994-2022) | 15 sports | 145 events | 117 NOCs

**Track 2: Fantasy Draft Model** - COMPLETE
- XGBoost prediction with portfolio optimization
- Budget-constrained roster selection (max 10 countries, $100 budget)
- Hyperparameters tuned via time-series cross-validation
- See GOALS.md for current status

## Coding Philosophy

- Update STATE.md often as source of truth
- Explicit, readable code with descriptive identifiers
- Section-level comments explaining intent before execution
- Design for reproducibility and inspectability
- Prefer scaffolding over clever shortcuts

## Commands

```bash
# Virtual environment
source .claude/claude_env.sh

# Data Pipeline (Track 1 - complete)
make all              # Run complete pipeline

# Fantasy Draft Model (Track 2 - complete)
python -m fantasy_olympics.cli tune --model placement --iterations 50   # Tune hyperparameters
python -m fantasy_olympics.cli train-placement                          # Train placement model
python -m fantasy_olympics.cli predict-placement --year 2026            # Generate predictions
python -m fantasy_olympics.cli draft                                     # Optimize roster

# Tests
python -m pytest tests/ -v
```

## Architecture

### Track 1: Data Pipeline (complete)

```
Edition Index → Event Inventory → Event HTML → Parsed JSON → Canonical Dataset
```

Scripts in `src/`: fetch_indexes.py, parse_indexes.py, fetch_events.py, parse_events.py, build_dataset.py

Config: `config.yml` (edition IDs 45-62, 4.0s rate limit)

### Track 2: Fantasy Draft Model

```
Data → Features → Predictor → Optimizer → Backtester
```

**Modules (`fantasy_olympics/`):**
- `data.py` - Historical data, fantasy scoring (Gold=3, Silver=2, Bronze=1)
- `features.py` - Lagged features, rolling statistics
- `predictor.py` - XGBoost regression with uncertainty (P25, P50, P75)
- `placement_predictor.py` - Placement-based prediction (recommended)
- `optimizer.py` - Greedy selection with 5 risk-aware strategies
- `backtester.py` - Rolling-origin validation
- `tuning.py` - Hyperparameter tuning with time-series CV

## Dependencies

Python 3.8+ with: numpy, pandas, scikit-learn, xgboost, scipy, requests, pyyaml, beautifulsoup4, pyarrow
