# GOALS

## North star
Build a Winter Olympics fantasy draft system with XGBoost prediction and portfolio optimization for medal-point forecasting and budget-constrained roster selection (max 10 countries, $100 budget).

## Current goals: Track 2 (Fantasy Draft Model)

1. ~~Create stable category taxonomy~~ ✓
	 - 5 categories: Alpine, Nordic, Skating, Sliding, Team
	 - 162 event mappings across 15 sports
	 - Deliverable: data/raw/category_map.csv

2. ~~Acquire and normalize medal data~~ ✓
	 - 2,061 medal records across 8 Olympics
	 - NOC normalization: ROC→RUS, SCG→SRB
	 - Deliverables: events.csv (35 medal-winning NOCs), costs.csv (29 countries)

3. ~~Build aggregated medal panel~~ ✓
	 - 1,400 rows: 8 years × 35 NOCs × 5 categories
	 - 483 non-zero entries (34.5% sparse)
	 - Deliverable: panel.parquet

4. ~~Engineer predictive features~~ ✓
	 - 33 columns: lags, rolling stats, trends, participation, country/category context, host indicator
	 - Deliverable: features.parquet

5. ~~Train XGBoost regression model~~ ✓
	 - Rolling-origin validation: RMSE=3.64, MAE=1.81, R²=0.696
	 - Hyperparameters: max_depth=4, lr=0.1, L1=0.1, L2=1.0
	 - Top features: points_roll3_sum (25%), points_roll2_mean (19%)
	 - Deliverables: xgb_points.json, feature_importance.csv, rolling_origin_validation.csv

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
