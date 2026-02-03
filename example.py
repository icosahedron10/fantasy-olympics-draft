"""
Example usage of Winter Olympics Fantasy Draft System.

Demonstrates:
1. Loading historical data
2. Training XGBoost model
3. Making predictions for future Olympics
4. Optimizing draft roster with budget constraints
5. Monte Carlo sampling for stochastic rosters
6. Risk-aware portfolio alternatives
7. Backtesting on historical data
"""

import numpy as np
import pandas as pd
from fantasy_olympics.data import load_historical_data, get_country_costs, get_all_categories
from fantasy_olympics.predictor import OlympicsPredictor
from fantasy_olympics.optimizer import DraftOptimizer
from fantasy_olympics.backtester import Backtester


def main():
    """Run complete example workflow."""
    
    print("=" * 80)
    print("Winter Olympics Fantasy Draft System - Example")
    print("=" * 80)
    
    # 1. Load historical data
    print("\n1. Loading historical Winter Olympics data (2002-2022)...")
    df = load_historical_data()
    print(f"   Loaded {len(df)} records covering {df['Year'].nunique()} Olympics")
    print(f"   Countries: {df['Country'].nunique()}")
    print(f"   Categories: {df['Category'].nunique()}")
    
    # 2. Train XGBoost model
    print("\n2. Training XGBoost model with lagged features...")
    predictor = OlympicsPredictor(lookback_olympics=6, random_state=42)
    metrics = predictor.train(df, validation_split=0.2)
    print(f"   Training RMSE: {metrics['train_rmse']:.2f}")
    print(f"   Validation RMSE: {metrics['val_rmse']:.2f}")
    print(f"   Validation MAE: {metrics['val_mae']:.2f}")
    
    # Show feature importance
    print("\n   Top 10 Most Important Features:")
    importance = predictor.get_feature_importance(top_n=10)
    for idx, row in importance.iterrows():
        print(f"      {row['Feature']}: {row['Importance']:.2f}")
    
    # 3. Make predictions for 2026
    print("\n3. Predicting 2026 Winter Olympics (Milan-Cortina)...")
    target_year = 2026
    predictions = predictor.predict(df, target_year)
    print(f"   Generated {len(predictions)} category-level predictions")
    
    # Aggregate to country totals
    country_totals = predictor.aggregate_to_country_totals(predictions)
    country_totals = country_totals.sort_values("Total_Points", ascending=False)
    print("\n   Top 10 Predicted Countries:")
    for idx, row in country_totals.head(10).iterrows():
        print(f"      {row['Country']}: {row['Total_Points']:.1f} points")
    
    # 4. Optimize roster with budget constraints
    print("\n4. Optimizing fantasy draft roster (≤10 countries, ≤$100 budget)...")
    country_costs = get_country_costs()
    optimizer = DraftOptimizer(max_countries=10, max_budget=100)
    roster = optimizer.optimize(country_totals, country_costs)
    
    print(f"   Selected {roster['num_countries']} countries")
    print(f"   Total cost: ${roster['total_cost']}")
    print(f"   Expected points: {roster['total_points']:.1f}")
    print("\n   Optimal Roster:")
    for country_info in roster['selected_countries']:
        print(f"      {country_info['Country']}: ${country_info['Cost']} "
              f"-> {country_info['Points']:.1f} pts "
              f"({country_info['Value_Per_Dollar']:.2f} pts/$)")
    
    # 5. Predictions with uncertainty
    print("\n5. Generating predictions with uncertainty estimates...")
    uncertain_predictions = predictor.predict_with_uncertainty(
        df, target_year, n_simulations=100
    )
    uncertain_totals = predictor.aggregate_to_country_totals(uncertain_predictions)
    
    # Add std to the aggregated totals
    country_std = uncertain_predictions.groupby("Country")["Std_Points"].apply(
        lambda x: np.sqrt((x ** 2).sum())
    ).reset_index()
    country_std.columns = ["Country", "Total_Std"]
    uncertain_totals = uncertain_totals.merge(country_std, on="Country")
    
    # Get percentiles for uncertainty totals
    for percentile in [25, 50, 75]:
        col_name = f"P{percentile}_Points"
        p_agg = uncertain_predictions.groupby("Country")[col_name].sum().reset_index()
        p_agg.columns = ["Country", f"Total_P{percentile}"]
        uncertain_totals = uncertain_totals.merge(p_agg, on="Country")
    
    uncertain_totals.rename(columns={
        "Total_Points": "Mean_Points",
        "Total_Std": "Std_Points",
        "Total_P25": "P25_Points",
        "Total_P50": "P50_Points",
        "Total_P75": "P75_Points"
    }, inplace=True)
    uncertain_totals = uncertain_totals.sort_values("Mean_Points", ascending=False)
    
    print("   Top 5 Countries with Uncertainty:")
    for idx, row in uncertain_totals.head(5).iterrows():
        print(f"      {row['Country']}: {row['Mean_Points']:.1f} ± {row['Std_Points']:.1f} pts")
    
    # 6. Monte Carlo sampling
    print("\n6. Running Monte Carlo simulation (1000 samples)...")
    mc_rosters = optimizer.monte_carlo_optimize(
        uncertain_totals, country_costs, n_samples=1000
    )
    mc_summary = optimizer.analyze_monte_carlo_results(mc_rosters)
    
    print(f"   Mean points across simulations: {mc_summary['mean_points']:.1f}")
    print(f"   Std of points: {mc_summary['std_points']:.1f}")
    print(f"   Range: [{mc_summary['min_points']:.1f}, {mc_summary['max_points']:.1f}]")
    print(f"   Mean Sharpe ratio: {mc_summary['mean_sharpe']:.2f}")
    print("\n   Most frequently selected countries:")
    for country, count in mc_summary['most_selected_countries'][:5]:
        print(f"      {country}: {count}/1000 ({100*count/1000:.1f}%)")
    
    # 7. Risk-aware alternatives
    print("\n7. Generating risk-aware roster alternatives...")
    risk_rosters = optimizer.get_risk_aware_rosters(
        uncertain_totals, country_costs, n_rosters=5
    )
    
    for roster in risk_rosters:
        print(f"\n   Strategy: {roster['strategy']}")
        print(f"      Expected points: {roster['total_points']:.1f}")
        print(f"      Cost: ${roster['total_cost']}")
        print(f"      Countries: {', '.join([c['Country'] for c in roster['selected_countries'][:5]])}")
    
    # 8. Backtesting
    print("\n8. Running backtesting on historical Olympics...")
    backtester = Backtester(lookback_olympics=6, max_countries=10, max_budget=100)
    
    # Backtest predictions
    print("\n   Backtesting predictions...")
    backtest_results = backtester.backtest_predictions(df, test_years=[2018, 2022])
    
    if len(backtest_results) > 0:
        metrics = backtester.calculate_metrics(backtest_results)
        print(f"      Overall RMSE: {metrics['overall_rmse']:.2f}")
        print(f"      Overall MAE: {metrics['overall_mae']:.2f}")
    
    # Backtest optimizer
    print("\n   Backtesting optimizer...")
    opt_backtest = backtester.backtest_optimizer(df, test_years=[2018, 2022])
    
    if len(opt_backtest) > 0:
        opt_metrics = backtester.calculate_optimizer_metrics(opt_backtest)
        print(f"      Mean efficiency: {opt_metrics['mean_efficiency']:.2%}")
        print(f"      Mean actual points: {opt_metrics['mean_actual_points']:.1f}")
        print(f"      Mean oracle points: {opt_metrics['mean_oracle_points']:.1f}")
    
    print("\n" + "=" * 80)
    print("Example complete! Fantasy draft system ready to use.")
    print("=" * 80)


if __name__ == "__main__":
    main()
