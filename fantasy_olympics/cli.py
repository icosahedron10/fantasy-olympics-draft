"""
Command-line interface for Winter Olympics Fantasy Draft System.

Commands:
    ingest         - Load and prepare data from Olympedia dataset
    build-panel    - Build aggregated medal panel by (year, noc, category)
    build-features - Engineer predictive features
    train          - Train XGBoost model with optional quantile regression
    train-placement - Train placement-based predictor (recommended)
    tune           - Tune XGBoost hyperparameters using cross-validation
    predict        - Generate predictions for a target year
    predict-placement - Generate placement-based predictions (recommended)
    draft          - Run portfolio optimization for roster selection
    backtest       - Run backtesting on historical data
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd


def cmd_ingest(args):
    """Load and prepare raw Olympedia data."""
    from .data import load_panel_data

    print("Loading Olympedia data...")

    # Load from canonical parquet file
    source_path = args.source or "data_final/olympedia_winter_1994_2022_event_noc_placements.parquet"

    if not os.path.exists(source_path):
        print(f"Error: Source file not found: {source_path}")
        sys.exit(1)

    df = pd.read_parquet(source_path)
    print(f"Loaded {len(df)} records from {source_path}")

    # Basic stats
    print(f"  Olympics: {df['year'].nunique()} ({df['year'].min()}-{df['year'].max()})")
    print(f"  NOCs: {df['noc'].nunique()}")
    print(f"  Events: {df['event_name'].nunique()}")

    # Save intermediate file
    output_path = args.output or "data/processed/raw_events.parquet"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(f"Saved to {output_path}")


def cmd_build_panel(args):
    """Build aggregated medal panel."""
    print("Building medal panel...")

    # Load category map
    category_map_path = args.category_map or "data/raw/category_map.csv"
    if os.path.exists(category_map_path):
        category_map = pd.read_csv(category_map_path)
        sport_to_category = dict(zip(category_map["sport"], category_map["category"]))
        print(f"Loaded {len(sport_to_category)} sport->category mappings")
    else:
        # Default mapping
        sport_to_category = {
            "Alpine Skiing": "Alpine",
            "Biathlon": "Nordic",
            "Bobsleigh": "Sliding",
            "Cross-Country Skiing": "Nordic",
            "Curling": "Team",
            "Figure Skating": "Skating",
            "Freestyle Skiing": "Alpine",
            "Ice Hockey": "Team",
            "Luge": "Sliding",
            "Nordic Combined": "Nordic",
            "Short Track Speed Skating": "Skating",
            "Skeleton": "Sliding",
            "Ski Jumping": "Nordic",
            "Snowboarding": "Alpine",
            "Speed Skating": "Skating",
        }
        print("Using default sport->category mapping")

    # Load source data
    source_path = args.source or "data_final/olympedia_winter_1994_2022_event_noc_placements.parquet"
    df = pd.read_parquet(source_path)

    # Map sports to categories
    df["category"] = df["sport"].map(sport_to_category)

    # Filter to medal placements only (1, 2, 3)
    medals = df[df["place"].isin([1, 2, 3])].copy()

    # Create medal columns
    medals["gold"] = (medals["place"] == 1).astype(int)
    medals["silver"] = (medals["place"] == 2).astype(int)
    medals["bronze"] = (medals["place"] == 3).astype(int)

    # Aggregate by year, noc, category
    panel = medals.groupby(["year", "noc", "category"]).agg({
        "gold": "sum",
        "silver": "sum",
        "bronze": "sum"
    }).reset_index()

    # Calculate fantasy points
    panel["points"] = panel["gold"] * 3 + panel["silver"] * 2 + panel["bronze"] * 1

    # Rename columns for consistency
    panel = panel.rename(columns={
        "gold": "gold_count",
        "silver": "silver_count",
        "bronze": "bronze_count"
    })

    # Expand to full panel (all year x noc x category combinations)
    years = panel["year"].unique()
    nocs = panel["noc"].unique()
    categories = panel["category"].dropna().unique()

    full_index = pd.MultiIndex.from_product(
        [years, nocs, categories],
        names=["year", "noc", "category"]
    )
    full_panel = pd.DataFrame(index=full_index).reset_index()

    panel = full_panel.merge(
        panel,
        on=["year", "noc", "category"],
        how="left"
    ).fillna(0)

    # Convert counts to int
    for col in ["gold_count", "silver_count", "bronze_count", "points"]:
        panel[col] = panel[col].astype(int)

    print(f"Built panel: {len(panel)} rows")
    print(f"  Years: {panel['year'].nunique()}")
    print(f"  NOCs: {panel['noc'].nunique()}")
    print(f"  Categories: {panel['category'].nunique()}")
    print(f"  Non-zero entries: {(panel['points'] > 0).sum()} ({100*(panel['points'] > 0).mean():.1f}%)")

    # Save
    output_path = args.output or "data/processed/panel.parquet"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    panel.to_parquet(output_path, index=False)
    print(f"Saved to {output_path}")


def cmd_build_features(args):
    """Engineer predictive features from panel data."""
    from .features import FeatureEngineer

    print("Building features...")

    # Load panel
    panel_path = args.panel or "data/processed/panel.parquet"
    panel = pd.read_parquet(panel_path)

    # Rename columns for feature engineer
    panel = panel.rename(columns={
        "year": "Year",
        "noc": "Country",
        "category": "Category",
        "gold_count": "Gold",
        "silver_count": "Silver",
        "bronze_count": "Bronze",
        "points": "Points"
    })

    # Build features
    lookback = args.lookback or 6
    fe = FeatureEngineer(lookback_olympics=lookback)
    features = fe.create_features(panel)

    print(f"Built features: {len(features)} rows, {len(features.columns)} columns")
    print(f"  Feature columns: {[c for c in features.columns if c not in ['Year', 'Country', 'Category']]}")

    # Save
    output_path = args.output or "data/processed/features.parquet"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    features.to_parquet(output_path, index=False)
    print(f"Saved to {output_path}")


def cmd_train(args):
    """Train XGBoost model with optional quantile regression."""
    from .predictor import OlympicsPredictor

    print("Training model...")

    # Load panel data
    panel_path = args.panel or "data/processed/panel.parquet"
    panel = pd.read_parquet(panel_path)

    # Rename columns
    panel = panel.rename(columns={
        "year": "Year",
        "noc": "Country",
        "category": "Category",
        "gold_count": "Gold",
        "silver_count": "Silver",
        "bronze_count": "Bronze",
        "points": "Points"
    })

    # Initialize predictor
    lookback = args.lookback or 6
    predictor = OlympicsPredictor(lookback_olympics=lookback, random_state=42)

    # Train main model
    print("Training point estimate model...")
    metrics = predictor.train(panel, validation_split=0.2)
    print(f"  Train RMSE: {metrics['train_rmse']:.3f}")
    print(f"  Val RMSE: {metrics['val_rmse']:.3f}")
    print(f"  Val MAE: {metrics['val_mae']:.3f}")

    # Train quantile models if requested
    if args.quantiles:
        print("\nTraining quantile models...")
        quantiles = [float(q) for q in args.quantiles.split(",")]
        q_metrics = predictor.train_quantile_models(panel, quantiles=quantiles)
        for k, v in q_metrics.items():
            print(f"  {k}: {v:.3f}")

    # Save models
    output_dir = args.output or "models"
    os.makedirs(output_dir, exist_ok=True)

    model_path = os.path.join(output_dir, "xgb_points.json")
    predictor.model.save_model(model_path)
    print(f"\nSaved point model to {model_path}")

    if predictor.quantile_models:
        predictor.save_quantile_models(output_dir)
        print(f"Saved quantile models to {output_dir}")

    # Save feature importance
    importance = predictor.get_feature_importance(top_n=20)
    importance_path = os.path.join(output_dir, "feature_importance.csv")
    importance.to_csv(importance_path, index=False)
    print(f"Saved feature importance to {importance_path}")


def cmd_predict(args):
    """Generate predictions for a target year."""
    from .predictor import OlympicsPredictor

    target_year = args.year
    print(f"Generating predictions for {target_year}...")

    # Load panel
    panel_path = args.panel or "data/processed/panel.parquet"
    panel = pd.read_parquet(panel_path)

    # Rename columns
    panel = panel.rename(columns={
        "year": "Year",
        "noc": "Country",
        "category": "Category",
        "gold_count": "Gold",
        "silver_count": "Silver",
        "bronze_count": "Bronze",
        "points": "Points"
    })

    # Initialize and load model
    lookback = args.lookback or 6
    predictor = OlympicsPredictor(lookback_olympics=lookback, random_state=42)

    model_dir = args.model_dir or "models"
    model_path = os.path.join(model_dir, "xgb_points.json")

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}. Run 'train' first.")
        sys.exit(1)

    # Load main model
    import xgboost as xgb
    predictor.model = xgb.XGBRegressor()
    predictor.model.load_model(model_path)

    # Load feature names from metadata
    metadata_path = os.path.join(model_dir, "model_metadata.json")
    if os.path.exists(metadata_path):
        with open(metadata_path) as f:
            metadata = json.load(f)
            predictor.feature_names = metadata.get("features", [])

    # Load quantile models if available
    quantile_metadata_path = os.path.join(model_dir, "quantile_models_metadata.json")
    if os.path.exists(quantile_metadata_path):
        print("Loading quantile models...")
        predictor.load_quantile_models(model_dir)

    # Generate predictions
    if predictor.quantile_models:
        predictions = predictor.predict_with_uncertainty(panel, target_year)
    else:
        predictions = predictor.predict(panel, target_year)

    print(f"Generated {len(predictions)} category-level predictions")

    # Save category predictions
    output_dir = args.output or "predictions"
    os.makedirs(output_dir, exist_ok=True)

    cat_path = os.path.join(output_dir, "category_point_distributions.parquet")
    predictions.to_parquet(cat_path, index=False)
    print(f"Saved category predictions to {cat_path}")

    # Aggregate to country totals
    country_totals = predictor.aggregate_to_country_totals(predictions)
    country_totals = country_totals.sort_values("Total_Points", ascending=False)

    country_path = os.path.join(output_dir, "country_values.parquet")
    country_totals.to_parquet(country_path, index=False)
    print(f"Saved country totals to {country_path}")

    # Display top countries
    print(f"\nTop 10 predicted countries for {target_year}:")
    for _, row in country_totals.head(10).iterrows():
        if "Std_Points" in row:
            print(f"  {row['Country']}: {row['Total_Points']:.1f} ± {row['Std_Points']:.1f}")
        else:
            print(f"  {row['Country']}: {row['Total_Points']:.1f}")


def cmd_draft(args):
    """Run portfolio optimization for roster selection."""
    from .optimizer import DraftOptimizer

    print("Running draft optimization...")

    # Load predictions
    predictions_path = args.predictions or "predictions/country_values.parquet"
    if not os.path.exists(predictions_path):
        print(f"Error: Predictions not found at {predictions_path}. Run 'predict' first.")
        sys.exit(1)

    predictions = pd.read_parquet(predictions_path)

    # Load costs
    costs_path = args.costs or "data/processed/costs.csv"
    if os.path.exists(costs_path):
        costs_df = pd.read_csv(costs_path)
        country_costs = dict(zip(costs_df["noc"], costs_df["cost"]))
    else:
        from .data import get_country_costs
        country_costs = get_country_costs()

    # Prepare predictions for optimizer
    if "Total_Points" in predictions.columns and "Mean_Points" not in predictions.columns:
        predictions = predictions.rename(columns={"Total_Points": "Mean_Points"})

    # Initialize optimizer
    max_countries = args.max_countries or 10
    max_budget = args.max_budget or 100
    optimizer = DraftOptimizer(max_countries=max_countries, max_budget=max_budget)

    # Output directory
    output_dir = args.output or "predictions"
    os.makedirs(output_dir, exist_ok=True)

    # Run different optimization strategies
    print("\n=== Max Expected Value Strategy ===")
    ev_pred = predictions[["Country", "Mean_Points"]].copy()
    ev_pred = ev_pred.rename(columns={"Mean_Points": "Total_Points"})
    roster_ev = optimizer.optimize(ev_pred, country_costs)

    print(f"Selected {roster_ev['num_countries']} countries, cost: ${roster_ev['total_cost']}")
    print(f"Expected points: {roster_ev['total_points']:.1f}")
    print("Roster:")
    for c in roster_ev["selected_countries"]:
        print(f"  {c['Country']}: ${c['Cost']} -> {c['Points']:.1f} pts")

    # Save EV roster
    ev_path = os.path.join(output_dir, "roster_best_ev.json")
    with open(ev_path, "w") as f:
        json.dump({
            "strategy": "max_expected_value",
            "total_points": roster_ev["total_points"],
            "total_cost": roster_ev["total_cost"],
            "countries": [c["Country"] for c in roster_ev["selected_countries"]]
        }, f, indent=2)

    # Risk-aware strategies if uncertainty data available
    if "Std_Points" in predictions.columns:
        print("\n=== Risk-Aware Strategies ===")
        rosters = optimizer.get_risk_aware_rosters(predictions, country_costs, n_rosters=5)

        for roster in rosters:
            print(f"\n{roster['strategy']}:")
            print(f"  Points: {roster['total_points']:.1f}, Cost: ${roster['total_cost']}")
            print(f"  Countries: {', '.join([c['Country'] for c in roster['selected_countries'][:5]])}")

        # Save risk-averse roster (conservative)
        conservative = [r for r in rosters if "Conservative" in r["strategy"]]
        if conservative:
            risk_path = os.path.join(output_dir, "roster_risk_averse.json")
            r = conservative[0]
            with open(risk_path, "w") as f:
                json.dump({
                    "strategy": r["strategy"],
                    "total_points": r["total_points"],
                    "total_cost": r["total_cost"],
                    "countries": [c["Country"] for c in r["selected_countries"]]
                }, f, indent=2)

    # Monte Carlo analysis
    if "Std_Points" in predictions.columns and args.monte_carlo:
        print("\n=== Monte Carlo Analysis ===")
        n_samples = args.monte_carlo
        mc_rosters = optimizer.monte_carlo_optimize(predictions, country_costs, n_samples=n_samples)
        mc_summary = optimizer.analyze_monte_carlo_results(mc_rosters)

        print(f"Samples: {n_samples}")
        print(f"Mean points: {mc_summary['mean_points']:.1f} ± {mc_summary['std_points']:.1f}")
        print(f"Range: [{mc_summary['min_points']:.1f}, {mc_summary['max_points']:.1f}]")

        # Save frequency analysis
        freq_path = os.path.join(output_dir, "roster_frequencies.csv")
        freq_df = pd.DataFrame(
            mc_summary["most_selected_countries"],
            columns=["Country", "Frequency"]
        )
        freq_df["Selection_Rate"] = freq_df["Frequency"] / n_samples
        freq_df.to_csv(freq_path, index=False)
        print(f"\nSaved selection frequencies to {freq_path}")


def cmd_tune(args):
    """Tune XGBoost hyperparameters using cross-validation."""
    from .tuning import run_tuning, OPTUNA_AVAILABLE

    model = args.model or "placement"
    method = args.method or "random"
    n_iter = args.iterations or 50
    target = args.target or "placement_mean"
    output_dir = args.output or "models"

    print(f"Tuning {model} model with {method} search ({n_iter} iterations)...")

    if method == "optuna" and not OPTUNA_AVAILABLE:
        print("Warning: Optuna not installed. Install with: pip install optuna")
        print("Falling back to random search.")
        method = "random"

    best_params, results = run_tuning(
        model=model,
        target=target,
        method=method,
        n_iter=n_iter,
        output_dir=output_dir,
        verbose=True
    )

    # Show how to use the best params
    print("\nTo train with these parameters, add them to your train command:")
    if model == "placement":
        print("  Update placement_predictor.py with the best params")
    else:
        print("  Pass params via train command (feature coming soon)")


def cmd_train_placement(args):
    """Train placement-based predictor."""
    from .placement_data import build_placement_panel
    from .placement_predictor import PlacementPredictor

    print("Training placement-based predictor...")

    # Build or load panel
    panel = build_placement_panel()
    print(f"Panel: {len(panel)} rows, {panel['noc'].nunique()} NOCs, {panel['year'].nunique()} Olympics")

    # Train predictor
    predictor = PlacementPredictor(random_state=42)
    metrics = predictor.train(panel)

    print("\nTraining metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.3f}")

    # Save models
    output_dir = args.output or "models"
    os.makedirs(output_dir, exist_ok=True)
    predictor.save_models(output_dir)
    print(f"\nSaved models to {output_dir}")


def cmd_predict_placement(args):
    """Generate placement-based predictions."""
    from .placement_data import build_placement_panel, get_country_costs
    from .placement_predictor import PlacementPredictor

    target_year = args.year
    n_mc = args.monte_carlo or 5000

    print(f"Generating placement-based predictions for {target_year}...")

    # Build panel
    panel = build_placement_panel()

    # Load or train predictor
    predictor = PlacementPredictor(random_state=42)
    model_dir = args.model_dir or "models"

    if os.path.exists(os.path.join(model_dir, "placement_predictor_metadata.json")):
        print("Loading trained models...")
        predictor.load_models(model_dir)
    else:
        print("Training models (no saved models found)...")
        predictor.train(panel)
        predictor.save_models(model_dir)

    # Generate predictions
    print(f"Running Monte Carlo simulation ({n_mc} samples)...")
    category_preds = predictor.predict(panel, target_year, n_mc_samples=n_mc)
    country_preds = predictor.predict_country_totals(panel, target_year, n_mc_samples=n_mc)

    # Save predictions
    output_dir = args.output or "predictions"
    os.makedirs(output_dir, exist_ok=True)

    cat_path = os.path.join(output_dir, "placement_category_predictions.parquet")
    category_preds.to_parquet(cat_path, index=False)
    print(f"Saved category predictions to {cat_path}")

    country_path = os.path.join(output_dir, "placement_country_predictions.parquet")
    country_preds.to_parquet(country_path, index=False)
    print(f"Saved country predictions to {country_path}")

    # Also save as CSV for easy viewing
    country_csv = os.path.join(output_dir, "placement_country_predictions.csv")
    country_preds.to_csv(country_csv, index=False)

    # Get costs and save combined view
    costs = get_country_costs(panel)
    country_preds["cost"] = country_preds["noc"].map(costs)
    country_preds["value_per_dollar"] = country_preds["mean_points"] / country_preds["cost"]

    print(f"\nTop 15 predicted countries for {target_year}:")
    print("-" * 70)
    print(f"{'NOC':<6} {'Mean':>8} {'±Std':>8} {'P20':>6} {'P50':>6} {'P80':>6} {'Cost':>6} {'Val/$':>6}")
    print("-" * 70)
    for _, row in country_preds.head(15).iterrows():
        print(f"{row['noc']:<6} {row['mean_points']:>8.1f} {row['std_points']:>8.1f} "
              f"{row['p20_points']:>6.0f} {row['p50_points']:>6.0f} {row['p80_points']:>6.0f} "
              f"{row['cost']:>6.1f} {row['value_per_dollar']:>6.2f}")


def cmd_backtest(args):
    """Run backtesting on historical data."""
    from .backtester import Backtester

    print("Running backtest...")

    # Load panel
    panel_path = args.panel or "data/processed/panel.parquet"
    panel = pd.read_parquet(panel_path)

    # Rename columns
    panel = panel.rename(columns={
        "year": "Year",
        "noc": "Country",
        "category": "Category",
        "gold_count": "Gold",
        "silver_count": "Silver",
        "bronze_count": "Bronze",
        "points": "Points"
    })

    # Determine test years
    all_years = sorted(panel["Year"].unique())
    if args.years:
        test_years = [int(y) for y in args.years.split(",")]
    else:
        # Use years with at least 2 prior Olympics for training
        test_years = [y for y in all_years if len([x for x in all_years if x < y]) >= 2]

    print(f"Test years: {test_years}")

    # Initialize backtester
    lookback = args.lookback or 6
    max_countries = args.max_countries or 10
    max_budget = args.max_budget or 100

    backtester = Backtester(
        lookback_olympics=lookback,
        max_countries=max_countries,
        max_budget=max_budget
    )

    # Run backtest
    report = backtester.generate_backtest_report(panel, test_years=test_years)

    # Display results
    print("\n=== Prediction Metrics ===")
    pred_metrics = report["prediction_metrics"]
    if pred_metrics:
        print(f"Overall RMSE: {pred_metrics['overall_rmse']:.2f}")
        print(f"Overall MAE: {pred_metrics['overall_mae']:.2f}")
        print(f"Predictions: {pred_metrics['num_predictions']}")

    print("\n=== Optimizer Metrics ===")
    opt_metrics = report["optimizer_metrics"]
    if opt_metrics:
        print(f"Mean actual points: {opt_metrics['mean_actual_points']:.1f}")
        print(f"Mean oracle points: {opt_metrics['mean_oracle_points']:.1f}")
        print(f"Mean efficiency: {opt_metrics['mean_efficiency']:.1%}")

    # Save results
    output_dir = args.output or "predictions"
    os.makedirs(output_dir, exist_ok=True)

    if len(report["prediction_results"]) > 0:
        pred_path = os.path.join(output_dir, "backtest_results.csv")
        report["prediction_results"].to_csv(pred_path, index=False)
        print(f"\nSaved prediction results to {pred_path}")

    if len(report["optimizer_results"]) > 0:
        opt_path = os.path.join(output_dir, "backtest_optimizer.csv")
        opt_df = pd.DataFrame(report["optimizer_results"])
        opt_df.to_csv(opt_path, index=False)
        print(f"Saved optimizer results to {opt_path}")

    # Baseline comparison
    print("\n=== Baseline Comparison ===")
    _run_baseline_comparison(panel, test_years, backtester, output_dir)


def _run_baseline_comparison(panel, test_years, backtester, output_dir):
    """Run baseline comparisons for backtest."""
    from .data import get_country_costs
    from .optimizer import DraftOptimizer

    costs_path = "data/processed/costs.csv"
    if os.path.exists(costs_path):
        costs_df = pd.read_csv(costs_path)
        country_costs = dict(zip(costs_df["noc"], costs_df["cost"]))
    else:
        country_costs = get_country_costs()

    optimizer = DraftOptimizer(
        max_countries=backtester.max_countries,
        max_budget=backtester.max_budget
    )

    results = []

    for test_year in test_years:
        train_data = panel[panel["Year"] < test_year]
        test_data = panel[panel["Year"] == test_year]

        if len(train_data) == 0 or len(test_data) == 0:
            continue

        # Actual totals for this year
        actual_totals = test_data.groupby("Country")["Points"].sum().reset_index()
        actual_totals = actual_totals.rename(columns={"Points": "Total_Points"})

        # Oracle (perfect foresight)
        oracle_roster = optimizer.optimize(actual_totals, country_costs)
        oracle_points = oracle_roster["total_points"]

        # Baseline 1: Lag-1 (use last Olympics)
        last_year = train_data["Year"].max()
        lag1_totals = train_data[train_data["Year"] == last_year].groupby("Country")["Points"].sum().reset_index()
        lag1_totals = lag1_totals.rename(columns={"Points": "Total_Points"})
        lag1_roster = optimizer.optimize(lag1_totals, country_costs)
        lag1_selected = [c["Country"] for c in lag1_roster["selected_countries"]]
        lag1_actual = test_data[test_data["Country"].isin(lag1_selected)]["Points"].sum()

        # Baseline 2: Rolling mean (last 3 Olympics)
        recent_years = sorted(train_data["Year"].unique())[-3:]
        roll_totals = train_data[train_data["Year"].isin(recent_years)].groupby("Country")["Points"].mean().reset_index()
        roll_totals = roll_totals.rename(columns={"Points": "Total_Points"})
        roll_roster = optimizer.optimize(roll_totals, country_costs)
        roll_selected = [c["Country"] for c in roll_roster["selected_countries"]]
        roll_actual = test_data[test_data["Country"].isin(roll_selected)]["Points"].sum()

        results.append({
            "year": test_year,
            "oracle_points": oracle_points,
            "lag1_points": lag1_actual,
            "lag1_efficiency": lag1_actual / oracle_points if oracle_points > 0 else 0,
            "rolling_mean_points": roll_actual,
            "rolling_mean_efficiency": roll_actual / oracle_points if oracle_points > 0 else 0,
        })

        print(f"\n{test_year}:")
        print(f"  Oracle: {oracle_points:.1f}")
        print(f"  Lag-1: {lag1_actual:.1f} ({100*lag1_actual/oracle_points:.1f}%)")
        print(f"  Rolling-3: {roll_actual:.1f} ({100*roll_actual/oracle_points:.1f}%)")

    # Save baseline comparison
    if results:
        baseline_path = os.path.join(output_dir, "baseline_comparison.csv")
        pd.DataFrame(results).to_csv(baseline_path, index=False)
        print(f"\nSaved baseline comparison to {baseline_path}")


def main():
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(
        description="Winter Olympics Fantasy Draft System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  ingest          Load raw Olympedia data
  build-panel     Build aggregated medal panel
  build-features  Engineer predictive features
  train           Train XGBoost model
  tune            Tune XGBoost hyperparameters
  predict         Generate predictions for target year
  draft           Run portfolio optimization
  backtest        Run historical backtesting

Example workflow:
  python -m fantasy_olympics.cli build-panel
  python -m fantasy_olympics.cli tune --model placement --iterations 50
  python -m fantasy_olympics.cli train --quantiles 0.2,0.5,0.8
  python -m fantasy_olympics.cli predict --year 2026
  python -m fantasy_olympics.cli draft --monte-carlo 1000
  python -m fantasy_olympics.cli backtest
"""
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Ingest command
    p_ingest = subparsers.add_parser("ingest", help="Load raw Olympedia data")
    p_ingest.add_argument("--source", help="Source parquet file")
    p_ingest.add_argument("--output", help="Output file path")

    # Build panel command
    p_panel = subparsers.add_parser("build-panel", help="Build aggregated medal panel")
    p_panel.add_argument("--source", help="Source parquet file")
    p_panel.add_argument("--category-map", help="Category mapping CSV")
    p_panel.add_argument("--output", help="Output parquet file")

    # Build features command
    p_features = subparsers.add_parser("build-features", help="Engineer predictive features")
    p_features.add_argument("--panel", help="Panel parquet file")
    p_features.add_argument("--lookback", type=int, help="Number of past Olympics to use")
    p_features.add_argument("--output", help="Output parquet file")

    # Train command
    p_train = subparsers.add_parser("train", help="Train XGBoost model")
    p_train.add_argument("--panel", help="Panel parquet file")
    p_train.add_argument("--lookback", type=int, help="Number of past Olympics")
    p_train.add_argument("--quantiles", help="Comma-separated quantiles (e.g., 0.2,0.5,0.8)")
    p_train.add_argument("--output", help="Output directory for models")

    # Predict command
    p_predict = subparsers.add_parser("predict", help="Generate predictions")
    p_predict.add_argument("--year", type=int, required=True, help="Target year to predict")
    p_predict.add_argument("--panel", help="Panel parquet file")
    p_predict.add_argument("--model-dir", help="Directory containing trained models")
    p_predict.add_argument("--lookback", type=int, help="Number of past Olympics")
    p_predict.add_argument("--output", help="Output directory for predictions")

    # Draft command
    p_draft = subparsers.add_parser("draft", help="Run portfolio optimization")
    p_draft.add_argument("--predictions", help="Predictions parquet file")
    p_draft.add_argument("--costs", help="Country costs CSV file")
    p_draft.add_argument("--max-countries", type=int, help="Maximum countries to select")
    p_draft.add_argument("--max-budget", type=int, help="Maximum budget")
    p_draft.add_argument("--monte-carlo", type=int, help="Number of Monte Carlo samples")
    p_draft.add_argument("--output", help="Output directory")

    # Backtest command
    p_backtest = subparsers.add_parser("backtest", help="Run backtesting")
    p_backtest.add_argument("--panel", help="Panel parquet file")
    p_backtest.add_argument("--years", help="Comma-separated test years")
    p_backtest.add_argument("--lookback", type=int, help="Number of past Olympics")
    p_backtest.add_argument("--max-countries", type=int, help="Maximum countries")
    p_backtest.add_argument("--max-budget", type=int, help="Maximum budget")
    p_backtest.add_argument("--output", help="Output directory")

    # Tune command
    p_tune = subparsers.add_parser("tune", help="Tune XGBoost hyperparameters")
    p_tune.add_argument("--model", choices=["points", "placement"], default="placement",
                        help="Model to tune (default: placement)")
    p_tune.add_argument("--method", choices=["random", "grid", "optuna"], default="random",
                        help="Search method (default: random)")
    p_tune.add_argument("--iterations", type=int, default=50,
                        help="Number of iterations/trials (default: 50)")
    p_tune.add_argument("--target", choices=["placement_mean", "placement_std", "entry_count"],
                        default="placement_mean",
                        help="Target variable for placement model (default: placement_mean)")
    p_tune.add_argument("--output", help="Output directory for results (default: models)")

    # Train placement command (recommended)
    p_train_pl = subparsers.add_parser("train-placement", help="Train placement-based predictor (recommended)")
    p_train_pl.add_argument("--output", help="Output directory for models")

    # Predict placement command (recommended)
    p_pred_pl = subparsers.add_parser("predict-placement", help="Generate placement-based predictions (recommended)")
    p_pred_pl.add_argument("--year", type=int, required=True, help="Target year to predict")
    p_pred_pl.add_argument("--model-dir", help="Directory containing trained models")
    p_pred_pl.add_argument("--monte-carlo", type=int, help="Number of Monte Carlo samples (default: 5000)")
    p_pred_pl.add_argument("--output", help="Output directory for predictions")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    # Dispatch to command handler
    commands = {
        "ingest": cmd_ingest,
        "build-panel": cmd_build_panel,
        "build-features": cmd_build_features,
        "train": cmd_train,
        "tune": cmd_tune,
        "predict": cmd_predict,
        "draft": cmd_draft,
        "backtest": cmd_backtest,
        "train-placement": cmd_train_placement,
        "predict-placement": cmd_predict_placement,
    }

    if args.command in commands:
        commands[args.command](args)
    else:
        print(f"Unknown command: {args.command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
