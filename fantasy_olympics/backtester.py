"""
Backtesting framework for Winter Olympics fantasy draft system.

Tests model performance on historical Olympics data.
"""

import pandas as pd
import numpy as np
from .predictor import OlympicsPredictor
from .optimizer import DraftOptimizer
from .data import get_country_costs


class Backtester:
    """
    Backtesting framework for fantasy draft system.
    
    Tests predictions and roster optimization on historical Olympics.
    """
    
    def __init__(self, lookback_olympics=6, max_countries=10, max_budget=100):
        """
        Initialize backtester.
        
        Args:
            lookback_olympics: Number of past Olympics to use for features
            max_countries: Maximum countries in roster
            max_budget: Maximum budget
        """
        self.lookback_olympics = lookback_olympics
        self.max_countries = max_countries
        self.max_budget = max_budget
    
    def backtest_predictions(self, df, test_years=None):
        """
        Backtest predictions on historical Olympics.
        
        Args:
            df: Full historical data
            test_years: List of years to test (None = all possible years)
            
        Returns:
            pd.DataFrame: Backtest results with predictions vs actuals
        """
        all_years = sorted(df["Year"].unique())
        
        if test_years is None:
            # Test on years that have enough history
            test_years = [y for y in all_years 
                         if len([x for x in all_years if x < y]) >= 2]
        
        results = []
        
        for test_year in test_years:
            print(f"Backtesting year {test_year}...")
            
            # Split data
            train_data = df[df["Year"] < test_year]
            test_data = df[df["Year"] == test_year]
            
            if len(train_data) == 0 or len(test_data) == 0:
                continue
            
            # Train model
            predictor = OlympicsPredictor(self.lookback_olympics)
            
            try:
                metrics = predictor.train(train_data)
                
                # Make predictions
                predictions = predictor.predict(train_data, test_year)
                
                # Aggregate to country totals
                pred_totals = predictor.aggregate_to_country_totals(predictions)
                
                # Get actual totals
                actual_totals = test_data.groupby("Country")["Points"].sum().reset_index()
                actual_totals = actual_totals.rename(columns={"Points": "Actual_Points"})
                
                # Merge predictions and actuals
                comparison = pred_totals.merge(
                    actual_totals, on="Country", how="outer"
                ).fillna(0)
                
                comparison["Year"] = test_year
                comparison["Error"] = comparison["Total_Points"] - comparison["Actual_Points"]
                comparison["Abs_Error"] = comparison["Error"].abs()
                comparison["Squared_Error"] = comparison["Error"] ** 2
                
                results.append(comparison)
                
            except Exception as e:
                print(f"Error backtesting year {test_year}: {e}")
                continue
        
        if len(results) == 0:
            return pd.DataFrame()
        
        return pd.concat(results, ignore_index=True)
    
    def backtest_optimizer(self, df, test_years=None):
        """
        Backtest optimizer on historical Olympics.
        
        Evaluates how well the optimizer would have performed on past Olympics.
        
        Args:
            df: Full historical data
            test_years: List of years to test (None = all possible years)
            
        Returns:
            list: List of backtest results for each year
        """
        all_years = sorted(df["Year"].unique())
        
        if test_years is None:
            test_years = [y for y in all_years 
                         if len([x for x in all_years if x < y]) >= 2]
        
        country_costs = get_country_costs()
        results = []
        
        for test_year in test_years:
            print(f"Backtesting optimizer for year {test_year}...")
            
            # Split data
            train_data = df[df["Year"] < test_year]
            test_data = df[df["Year"] == test_year]
            
            if len(train_data) == 0 or len(test_data) == 0:
                continue
            
            # Train and predict
            predictor = OlympicsPredictor(self.lookback_olympics)
            
            try:
                predictor.train(train_data)
                predictions = predictor.predict(train_data, test_year)
                pred_totals = predictor.aggregate_to_country_totals(predictions)
                
                # Optimize roster
                optimizer = DraftOptimizer(self.max_countries, self.max_budget)
                roster = optimizer.optimize(pred_totals, country_costs)
                
                # Calculate actual performance
                selected_countries = [c["Country"] for c in roster["selected_countries"]]
                actual_points = test_data[
                    test_data["Country"].isin(selected_countries)
                ]["Points"].sum()
                
                # Calculate best possible performance (oracle)
                actual_totals = test_data.groupby("Country")["Points"].sum().reset_index()
                actual_totals = actual_totals.rename(columns={"Points": "Total_Points"})
                oracle_roster = optimizer.optimize(actual_totals, country_costs)
                oracle_points = oracle_roster["total_points"]
                
                result = {
                    "year": test_year,
                    "predicted_points": roster["total_points"],
                    "actual_points": actual_points,
                    "oracle_points": oracle_points,
                    "total_cost": roster["total_cost"],
                    "num_countries": roster["num_countries"],
                    "selected_countries": selected_countries,
                    "efficiency": actual_points / oracle_points if oracle_points > 0 else 0,
                }
                
                results.append(result)
                
            except Exception as e:
                print(f"Error backtesting optimizer for year {test_year}: {e}")
                continue
        
        return results
    
    def calculate_metrics(self, backtest_results):
        """
        Calculate summary metrics from backtest results.
        
        Args:
            backtest_results: DataFrame from backtest_predictions
            
        Returns:
            dict: Summary metrics
        """
        if len(backtest_results) == 0:
            return {}
        
        # Overall metrics
        rmse = np.sqrt(backtest_results["Squared_Error"].mean())
        mae = backtest_results["Abs_Error"].mean()
        
        # Per-year metrics
        yearly_metrics = backtest_results.groupby("Year").agg({
            "Squared_Error": "mean",
            "Abs_Error": "mean",
        }).reset_index()
        
        yearly_metrics["RMSE"] = np.sqrt(yearly_metrics["Squared_Error"])
        yearly_metrics = yearly_metrics.rename(columns={"Abs_Error": "MAE"})
        
        return {
            "overall_rmse": rmse,
            "overall_mae": mae,
            "yearly_metrics": yearly_metrics,
            "num_predictions": len(backtest_results),
        }
    
    def calculate_optimizer_metrics(self, optimizer_results):
        """
        Calculate summary metrics from optimizer backtest results.
        
        Args:
            optimizer_results: List from backtest_optimizer
            
        Returns:
            dict: Summary metrics
        """
        if len(optimizer_results) == 0:
            return {}
        
        actual_points = [r["actual_points"] for r in optimizer_results]
        predicted_points = [r["predicted_points"] for r in optimizer_results]
        oracle_points = [r["oracle_points"] for r in optimizer_results]
        efficiencies = [r["efficiency"] for r in optimizer_results]
        
        return {
            "mean_actual_points": np.mean(actual_points),
            "mean_predicted_points": np.mean(predicted_points),
            "mean_oracle_points": np.mean(oracle_points),
            "mean_efficiency": np.mean(efficiencies),
            "prediction_error": np.mean([abs(a - p) for a, p in zip(actual_points, predicted_points)]),
            "num_backtests": len(optimizer_results),
        }
    
    def generate_backtest_report(self, df, test_years=None):
        """
        Generate comprehensive backtest report.

        Args:
            df: Full historical data
            test_years: List of years to test

        Returns:
            dict: Complete backtest report
        """
        print("Running prediction backtest...")
        pred_results = self.backtest_predictions(df, test_years)
        pred_metrics = self.calculate_metrics(pred_results)

        print("\nRunning optimizer backtest...")
        opt_results = self.backtest_optimizer(df, test_years)
        opt_metrics = self.calculate_optimizer_metrics(opt_results)

        print("\nRunning baseline comparison...")
        baseline_results = self.backtest_baselines(df, test_years)

        report = {
            "prediction_metrics": pred_metrics,
            "optimizer_metrics": opt_metrics,
            "prediction_results": pred_results,
            "optimizer_results": opt_results,
            "baseline_results": baseline_results,
        }

        return report

    def backtest_baselines(self, df, test_years=None):
        """
        Backtest baseline strategies for comparison.

        Baselines:
        - Lag-1: Use previous Olympics values
        - Rolling-mean: Average of last 3 Olympics
        - Greedy value-per-cost: Simple greedy without prediction

        Args:
            df: Full historical data
            test_years: List of years to test

        Returns:
            list: Baseline results for each test year
        """
        all_years = sorted(df["Year"].unique())

        if test_years is None:
            test_years = [y for y in all_years
                         if len([x for x in all_years if x < y]) >= 2]

        country_costs = get_country_costs()
        results = []

        for test_year in test_years:
            train_data = df[df["Year"] < test_year]
            test_data = df[df["Year"] == test_year]

            if len(train_data) == 0 or len(test_data) == 0:
                continue

            # Actual performance (oracle)
            actual_totals = test_data.groupby("Country")["Points"].sum().reset_index()
            actual_totals = actual_totals.rename(columns={"Points": "Total_Points"})

            optimizer = DraftOptimizer(self.max_countries, self.max_budget)
            oracle_roster = optimizer.optimize(actual_totals, country_costs)
            oracle_points = oracle_roster["total_points"]

            result = {
                "year": test_year,
                "oracle_points": oracle_points,
            }

            # Baseline 1: Lag-1
            last_year = train_data["Year"].max()
            lag1_totals = train_data[train_data["Year"] == last_year].groupby("Country")["Points"].sum().reset_index()
            lag1_totals = lag1_totals.rename(columns={"Points": "Total_Points"})
            lag1_roster = optimizer.optimize(lag1_totals, country_costs)
            lag1_selected = [c["Country"] for c in lag1_roster["selected_countries"]]
            lag1_actual = test_data[test_data["Country"].isin(lag1_selected)]["Points"].sum()

            result["lag1_points"] = lag1_actual
            result["lag1_efficiency"] = lag1_actual / oracle_points if oracle_points > 0 else 0

            # Baseline 2: Rolling mean (last 3)
            recent_years = sorted(train_data["Year"].unique())[-3:]
            roll_totals = train_data[train_data["Year"].isin(recent_years)].groupby("Country")["Points"].mean().reset_index()
            roll_totals = roll_totals.rename(columns={"Points": "Total_Points"})
            roll_roster = optimizer.optimize(roll_totals, country_costs)
            roll_selected = [c["Country"] for c in roll_roster["selected_countries"]]
            roll_actual = test_data[test_data["Country"].isin(roll_selected)]["Points"].sum()

            result["rolling_mean_points"] = roll_actual
            result["rolling_mean_efficiency"] = roll_actual / oracle_points if oracle_points > 0 else 0

            # Baseline 3: Greedy value-per-cost (using all historical average)
            all_avg = train_data.groupby("Country")["Points"].mean().reset_index()
            all_avg = all_avg.rename(columns={"Points": "Total_Points"})
            greedy_roster = optimizer.optimize(all_avg, country_costs)
            greedy_selected = [c["Country"] for c in greedy_roster["selected_countries"]]
            greedy_actual = test_data[test_data["Country"].isin(greedy_selected)]["Points"].sum()

            result["greedy_points"] = greedy_actual
            result["greedy_efficiency"] = greedy_actual / oracle_points if oracle_points > 0 else 0

            results.append(result)

        return results
