# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Winter Olympics fantasy draft optimization system with two parallel tracks:

**Track 1: Olympedia Data Pipeline** - Extracts clean event-level medal data from Olympedia (1994-2022, 8 Olympics) to produce a canonical dataset with schema: (year, NOC, sport, event, medal_or_placement)

**Track 2: Fantasy Draft Model** - XGBoost-based prediction system with portfolio optimization for medal-point forecasting and budget-constrained roster selection (max 10 countries, $100 budget)

## Coding Philosophy

- Update STATE.md often, use it as a source of truth.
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

# Data Pipeline (Makefile targets)
make fetch_indexes    # Fetch edition index pages from Olympedia
make parse_indexes    # Parse indexes to event inventory JSON
make fetch_events     # Fetch all event result pages
make parse_events     # Parse events to intermediate JSON
make build_dataset    # Build canonical parquet/csv dataset
make validate         # Validate dataset integrity
make all              # Run complete pipeline

# Fantasy Draft Model
python example.py     # Full workflow demonstration

# Tests
python -m pytest tests/ -v
python -m pytest tests/test_fantasy_olympics.py::TestPredictor::test_train -v

# Virtual environment
source .claude/claude_env.sh
```

## Architecture

### Track 1: Olympedia Data Pipeline

```
Edition Index → Event Inventory → Event HTML → Parsed JSON → Canonical Dataset
```

**Pipeline scripts (`src/`):**
- `fetch_indexes.py` - Fetches edition index pages with rate limiting and retry logic
- `parse_indexes.py` - Parses HTML to extract event inventory (sport, event, result_id)
- `fetch_events.py` - Fetches all event result pages (resumable, 4s rate limit)
- `parse_events.py` - Extracts placements/medals from result tables
- `validate_cached_html.py` - Quality validation for cached HTML files
- `test_rate_limit.py` - Empirical rate limit testing utility

**Configuration:**
- `config.yml` - Edition IDs, year mappings, rate_limit_seconds (4.0)
- Edition mapping: 45→1994, 46→1998, 47→2002, 49→2006, 57→2010, 58→2014, 60→2018, 62→2022

**Data directories:**
- `data_raw/olympedia/html/` - Cached HTML files
- `data_raw/olympedia/index/` - Event inventory JSON
- `data_intermediate/` - Parsed event records
- `data_final/` - Canonical dataset (parquet, csv.gz)

### Track 2: Fantasy Draft Model

```
Data → Features → Predictor → Optimizer → Backtester
```

**Core modules (`fantasy_olympics/`):**
- `data.py` - Historical data, fantasy scoring (Gold=3, Silver=2, Bronze=1), country costs
- `features.py` - Lagged features, rolling statistics, country/category aggregations
- `predictor.py` - XGBoost regression with uncertainty estimation (P25, P50, P75)
- `optimizer.py` - Greedy selection with 5 risk-aware strategies
- `backtester.py` - Rolling-origin validation on historical Olympics

**Key constants:**
- `EPSILON = 0.01` - Prevents division by zero in Sharpe ratio
- `RISK_PENALTY = 0.5` - Risk adjustment for minimum variance strategy

## Dependencies

Python 3.8+ with: numpy, pandas, scikit-learn, xgboost, scipy, requests, pyyaml, beautifulsoup4, pyarrow
