# GOALS

## North star
Build a Winter Olympics fantasy draft system with XGBoost prediction and portfolio optimization for medal-point forecasting and budget-constrained roster selection (max 10 countries, $100 budget).

## Current goals: Track 2 (Fantasy Draft Model)

1. Create stable category taxonomy
	 - Deterministic mapping of all medal events to 15 categories
	 - Categories: Alpine skiing, Biathlon, Bobsleigh, Cross-country skiing, Curling, Figure skating, Freestyle skiing, Ice hockey, Luge, Nordic combined, Short track speed skating, Skeleton, Ski jumping, Snowboard, Speed skating
	 - Men/women/mixed events merged at category level
	 - Deliverable: data/raw/category_map.csv

2. Acquire and normalize medal data
	 - Event-level medal results for all 8 Olympics (1994-2022)
	 - NOC normalization with geopolitical edge cases (ROC, OAR, EUN)
	 - Deliverables: events table, costs table

3. Build aggregated medal panel
	 - Panel per (year, noc, category): gold_count, silver_count, bronze_count
	 - Fantasy points: 3*gold + 2*silver + 1*bronze
	 - Dense panel with zeros for missing combinations
	 - Deliverable: data/processed/panel.parquet

4. Engineer predictive features
	 - Lagged targets: points_lag1/2/3, medal counts
	 - Rolling aggregates: points_roll2/3_mean/sum
	 - Trend features: points_trend_12/23, points_accel
	 - Country/category context features
	 - Host indicator
	 - Deliverable: data/processed/features.parquet

5. Train XGBoost regression model
	 - Rolling-origin validation (train on past, validate on held-out year)
	 - Hyperparameters: max_depth 3-5, learning_rate 0.05-0.15, strong L2
	 - Deliverable: models/xgb_points.json

6. Generate outcome uncertainty estimates
	 - Quantile regression: q=0.2, 0.5, 0.8
	 - Per (noc, category): p20, p50, p80 predictions
	 - Deliverable: predictions/category_point_distributions.parquet

7. Aggregate category predictions to country totals
	 - Sum across categories: mean_points, p20/p50/p80_points
	 - Deliverable: predictions/country_values.parquet

8. Implement portfolio optimization
	 - Deterministic: maximize EV subject to budget<=100, countries<=10
	 - Stochastic: 1,000+ Monte Carlo runs
	 - Deliverables: roster_best_ev.json, roster_risk_averse.json, roster_frequencies.csv

9. Implement backtesting framework
	 - For each of 8 Olympics: train, predict, optimize, score
	 - Baselines: lag-1, rolling-mean, greedy value-per-cost
	 - Deliverables: backtest_results.csv, baseline_comparison.csv

10. Build integrated CLI
	 - Commands: ingest, build-panel, build-features, train, draft, backtest
	 - End-to-end pipeline without leakage
