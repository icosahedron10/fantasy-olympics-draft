# GOALS
The North Star goal represents the guiding star, a goal that will not change throughout development.

## North star
- Build a clean, event-level Winter Olympics dataset from Olympedia with canonical row schema: (year, NOC, sport, event, medal_or_placement)

## Completed goals

1. ~~Set up repository structure and configuration~~ ✓
	 - Directory structure created: data_raw/olympedia/{html,index}, data_intermediate/, data_final/, src/, logs/, docs/
	 - config.yml created with edition mappings and rate limiting
	 - Makefile created with all required targets

2. ~~Fetch and parse edition index pages~~ ✓
	 - All 6 edition index pages fetched and cached
	 - manifest.csv tracks all fetched files with SHA-256 hashes
	 - 557 total events extracted across 6 Olympics (15 sports each)
	 - Event inventory JSON files created for each edition

3. ~~Fetch and parse event result pages~~ ✓
	 - All 557 result URLs fetched with 4.0s rate limit
	 - Raw HTML saved to data_raw/olympedia/html/results_{result_id}.html with manifest entry
	 - Parsed data saved to data_intermediate/event_{result_id}.json (557 files)
	 - 20,963 records extracted with schema: year, noc, sport, event, medal_or_placement, edition_id, result_id, source_url
	 - NOC extracted from anchor tag matching [A-Z]{3}
	 - Placements preserved verbatim; medals formatted as "placement|Gold"
	 - Fixed parser to handle "Pair" header in figure skating/luge doubles events

4. ~~Build and validate canonical dataset~~ ✓
	 - Canonical dataset: olympedia_winter_2002_2022_event_noc_placements.parquet and .csv.gz
	 - 20,656 records (307 exact duplicates removed)
	 - Column order: year, noc, sport, event, medal_or_placement, edition_id, result_id, source_url
	 - duplicates_exact.csv generated (307 rows)
	 - source_coverage_report.csv generated with row counts, HTML presence, SHA-256 per result_id
	 - All 6 Winter Games (2002-2022) present; 557 events; every event traceable to raw HTML
	 - Medal sanity warnings for ties (expected, not errors)

## Current goals (tight scope)

### Track 2: Fantasy Draft Model

3. Create stable category taxonomy
	 - Acceptance criteria:
		 - Deterministic mapping of all medal events to categories
		 - 15 categories covering all Winter Olympics disciplines: Alpine skiing, Biathlon, Bobsleigh, Cross-country skiing, Curling, Figure skating, Freestyle skiing, Ice hockey, Luge, Nordic combined, Short track speed skating, Skeleton, Ski jumping, Snowboard, Speed skating
		 - Covers last 6 Winter Olympics without gaps
		 - Men/women/mixed events merged at category level
		 - Deliverable: data/raw/category_map.csv with columns (sport, event, category)
	 - Notes: Coarse enough to reduce sparsity, fine enough to capture specialization

4. Acquire and normalize medal data
	 - Acceptance criteria:
		 - Event-level medal results collected for last 6 Winter Olympics (2002-2022)
		 - All country identifiers normalized to NOC codes
		 - Geopolitical edge cases (ROC, OAR, etc.) resolved via deterministic mapping
		 - Two canonical tables created: events table with (year, sport, discipline, event, gender, noc, medal) and costs table with (noc, cost)
		 - No missing medals; medal counts match official counts
	 - Notes: Source data integrated from Olympedia extraction and external cost data

5. Build aggregated medal panel
	 - Acceptance criteria:
		 - Medal results joined to category mapping
		 - Panel aggregated per (year, noc, category) with counts: gold_count, silver_count, bronze_count
		 - Fantasy points computed as: 3*gold + 2*silver + 1*bronze
		 - Dense panel created over all valid (year, noc, category) combinations
		 - Missing observations filled with zeros
		 - Deliverable: data/processed/panel.parquet with columns (year, noc, category, gold_count, silver_count, bronze_count, points)
	 - Notes: Natural key is (year, noc, category)

6. Engineer predictive features
	 - Acceptance criteria:
		 - All features computable using only past Olympics (no future leakage)
		 - Lagged target features: points_lag1/2/3, gold/silver/bronze_lag1/2/3
		 - Rolling aggregates: points_roll2/3_mean, points_roll2/3_sum
		 - Trend features: points_trend_12, points_trend_23, points_accel
		 - Participation indicators: nonzero_lag1, nonzero_roll3
		 - Country strength features: country_points_total, country_points_total_lag1/2/3, category_share_lag1, category_share_roll3
		 - Category context: category_total_points, category_total_points_lag1/2/3
		 - Host indicator: is_host_country for prediction year
		 - Deliverable: data/processed/features.parquet with all engineered features
	 - Notes: Features enable robust time-series prediction with minimal data leakage

7. Train XGBoost regression model
	 - Acceptance criteria:
		 - Model predicts points per (year, noc, category) using regression formulation
		 - Rolling-origin validation: for each Olympic year, train on all earlier years, validate on held-out year
		 - Hyperparameters: max_depth 3-5, learning_rate 0.05-0.15, subsample 0.7-1.0, colsample_bytree 0.7-1.0 with strong L2 regularization
		 - Objective: reg:squarederror (or reg:pseudohubererror if outliers dominate)
		 - No time leakage in validation folds
		 - Deliverable: models/xgb_points.json, feature importance report
	 - Notes: Conservative hyperparameters mitigate overfitting; rolling-origin ensures time-ordered evaluation

8. Generate outcome uncertainty estimates
	 - Acceptance criteria:
		 - Quantile regression models trained for q=0.2, 0.5, 0.8
		 - Per (noc, category): p20, p50, p80 predictions generated
		 - All quantile predictions non-negative (clamp at zero)
		 - Alternative method (residual bootstrapping) optionally available
		 - Deliverable: predictions/category_point_distributions.parquet with columns (year, noc, category, p20, p50, p80)
	 - Notes: Quantile regression preferred for stochastic roster generation; captures outcome distribution

9. Aggregate category predictions to country totals
	 - Acceptance criteria:
		 - Per country: compute mean_points, p20_points, p50_points, p80_points by summing across categories
		 - For Monte Carlo: ensure category-level sampling aggregates correctly to country level
		 - Deliverable: predictions/country_values.parquet with columns (year, noc, mean_points, p20_points, p50_points, p80_points)
	 - Notes: Enables efficient portfolio optimization

10. Implement portfolio optimization (deterministic and stochastic)
	 - Acceptance criteria:
		 - Deterministic optimization: maximize sum(mean_points[c] * x[c]) subject to budget <= 100, countries <= 10, x[c] ∈ {0,1}
		 - Solver: ILP (PuLP or OR-Tools) or DP knapsack with cardinality constraint
		 - Stochastic generation: 1,000+ Monte Carlo runs sampling country outcomes and resolving optimizer
		 - Outputs: best EV roster, risk-averse roster (maximizing p20), selection frequency per country
		 - Deliverables: outputs/roster_best_ev.json, outputs/roster_risk_averse.json, outputs/roster_frequencies.csv
	 - Notes: Stochastic approach identifies core vs. flex countries in draft

11. Implement comprehensive backtesting framework
	 - Acceptance criteria:
		 - For each of 6 Olympics: train on earlier years, predict held-out year, optimize roster, score with actual medals
		 - Baselines: lag-1 points, rolling-mean points, greedy value-per-cost heuristic (all under constraints)
		 - Metrics: mean/median roster score, 20th percentile score, regret vs. hindsight-optimal roster
		 - Strict time ordering prevents leakage
		 - Deliverables: reports/backtest_results.csv, reports/baseline_comparison.csv
	 - Notes: Demonstrates non-trivial lift over baselines; validates model generalization

12. Build integrated CLI and program structure
	 - Acceptance criteria:
		 - Source code organized: src/data/{ingest.py, build_panel.py}, src/features/build_features.py, src/model/{train.py, predict.py}, src/optimize/{knapsack.py, monte_carlo.py}, src/backtest/run_backtest.py, src/cli.py
		 - Data directories created: data/raw/, data/processed/, models/, predictions/, outputs/, reports/
		 - CLI commands functional: ingest, build-panel, build-features, train, draft --costs FILE --k INT, backtest
		 - End-to-end pipeline runs without errors or leakage
		 - Deterministic and stochastic rosters producible under constraints
	 - Notes: Complete V1 implementation with documented limitations (sparse panel, 6 Olympics, category quality dependency)
