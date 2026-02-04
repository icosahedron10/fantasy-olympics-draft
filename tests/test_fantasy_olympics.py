"""
Tests for Winter Olympics Fantasy Draft System.
"""

import unittest
import numpy as np
import pandas as pd
from fantasy_olympics.data import load_historical_data, get_country_costs
from fantasy_olympics.features import FeatureEngineer
from fantasy_olympics.predictor import OlympicsPredictor
from fantasy_olympics.optimizer import DraftOptimizer
from fantasy_olympics.backtester import Backtester


class TestData(unittest.TestCase):
    """Test data loading and utilities."""
    
    def test_load_historical_data(self):
        """Test loading historical data."""
        df = load_historical_data()
        
        # Check dataframe structure
        self.assertIsInstance(df, pd.DataFrame)
        self.assertIn("Year", df.columns)
        self.assertIn("Country", df.columns)
        self.assertIn("Category", df.columns)
        self.assertIn("Points", df.columns)
        
        # Check data integrity
        self.assertGreater(len(df), 0)
        self.assertTrue((df["Points"] >= 0).all())
        
        # Check fantasy points calculation
        calculated_points = df["Gold"] * 3 + df["Silver"] * 2 + df["Bronze"] * 1
        self.assertTrue((calculated_points == df["Points"]).all())
    
    def test_get_country_costs(self):
        """Test country costs retrieval."""
        costs = get_country_costs()
        
        self.assertIsInstance(costs, dict)
        self.assertGreater(len(costs), 0)
        
        # Check all costs are positive
        for cost in costs.values():
            self.assertGreater(cost, 0)


class TestFeatureEngineer(unittest.TestCase):
    """Test feature engineering."""
    
    def setUp(self):
        """Set up test data."""
        self.df = load_historical_data()
        self.feature_engineer = FeatureEngineer(lookback_olympics=6)
    
    def test_create_features(self):
        """Test feature creation."""
        features = self.feature_engineer.create_features(self.df)
        
        self.assertIsInstance(features, pd.DataFrame)
        self.assertGreater(len(features), 0)
        
        # Check required columns exist
        self.assertIn("Year", features.columns)
        self.assertIn("Country", features.columns)
        self.assertIn("Category", features.columns)
        
        # Check lagged features exist
        self.assertIn("lag_1_points", features.columns)
        self.assertIn("mean_points", features.columns)
    
    def test_prepare_training_data(self):
        """Test training data preparation."""
        X, y, metadata = self.feature_engineer.prepare_training_data(self.df)
        
        self.assertIsInstance(X, pd.DataFrame)
        self.assertIsInstance(y, pd.Series)
        self.assertIsInstance(metadata, pd.DataFrame)
        
        # Check shapes match
        self.assertEqual(len(X), len(y))
        self.assertEqual(len(X), len(metadata))


class TestPredictor(unittest.TestCase):
    """Test XGBoost predictor."""
    
    def setUp(self):
        """Set up test data."""
        self.df = load_historical_data()
        self.predictor = OlympicsPredictor(lookback_olympics=6, random_state=42)
    
    def test_train(self):
        """Test model training."""
        metrics = self.predictor.train(self.df, validation_split=0.2)
        
        self.assertIsInstance(metrics, dict)
        self.assertIn("train_rmse", metrics)
        self.assertIn("val_rmse", metrics)
        
        # Check metrics are reasonable
        self.assertGreater(metrics["train_rmse"], 0)
        self.assertGreater(metrics["val_rmse"], 0)
    
    def test_predict(self):
        """Test predictions."""
        self.predictor.train(self.df)
        
        # Predict for a future year
        predictions = self.predictor.predict(self.df, target_year=2026)
        
        self.assertIsInstance(predictions, pd.DataFrame)
        self.assertGreater(len(predictions), 0)
        self.assertIn("Predicted_Points", predictions.columns)
        
        # Check predictions are non-negative
        self.assertTrue((predictions["Predicted_Points"] >= 0).all())
    
    def test_predict_with_uncertainty(self):
        """Test uncertainty predictions."""
        self.predictor.train(self.df)
        
        predictions = self.predictor.predict_with_uncertainty(
            self.df, target_year=2026, n_simulations=10
        )
        
        self.assertIsInstance(predictions, pd.DataFrame)
        self.assertIn("Mean_Points", predictions.columns)
        self.assertIn("Std_Points", predictions.columns)
        
        # Check uncertainty is non-negative
        self.assertTrue((predictions["Std_Points"] >= 0).all())
    
    def test_aggregate_to_country_totals(self):
        """Test aggregation to country totals."""
        self.predictor.train(self.df)
        predictions = self.predictor.predict(self.df, target_year=2026)
        
        totals = self.predictor.aggregate_to_country_totals(predictions)
        
        self.assertIsInstance(totals, pd.DataFrame)
        self.assertIn("Country", totals.columns)
        self.assertIn("Total_Points", totals.columns)
        
        # Check each country appears once
        self.assertEqual(len(totals), totals["Country"].nunique())


class TestOptimizer(unittest.TestCase):
    """Test draft optimizer."""
    
    def setUp(self):
        """Set up test data."""
        self.df = load_historical_data()
        self.predictor = OlympicsPredictor(lookback_olympics=6, random_state=42)
        self.predictor.train(self.df)
        
        predictions = self.predictor.predict(self.df, target_year=2026)
        self.country_totals = self.predictor.aggregate_to_country_totals(predictions)
        self.country_costs = get_country_costs()
        
        self.optimizer = DraftOptimizer(max_countries=10, max_budget=100)
    
    def test_optimize(self):
        """Test roster optimization."""
        roster = self.optimizer.optimize(self.country_totals, self.country_costs)
        
        self.assertIsInstance(roster, dict)
        self.assertIn("selected_countries", roster)
        self.assertIn("total_points", roster)
        self.assertIn("total_cost", roster)
        
        # Check constraints
        self.assertLessEqual(roster["num_countries"], 10)
        self.assertLessEqual(roster["total_cost"], 100)
        self.assertGreater(roster["total_points"], 0)
    
    def test_monte_carlo_optimize(self):
        """Test Monte Carlo optimization."""
        uncertain_predictions = self.predictor.predict_with_uncertainty(
            self.df, target_year=2026, n_simulations=10
        )
        uncertain_totals = self.predictor.aggregate_to_country_totals(uncertain_predictions)
        
        # Add std
        country_std = uncertain_predictions.groupby("Country")["Std_Points"].apply(
            lambda x: np.sqrt((x ** 2).sum())
        ).reset_index()
        country_std.columns = ["Country", "Total_Std"]
        uncertain_totals = uncertain_totals.merge(country_std, on="Country")
        uncertain_totals.rename(columns={"Total_Points": "Mean_Points"}, inplace=True)
        uncertain_totals["Std_Points"] = uncertain_totals["Total_Std"]
        
        mc_rosters = self.optimizer.monte_carlo_optimize(
            uncertain_totals, self.country_costs, n_samples=10
        )
        
        self.assertIsInstance(mc_rosters, list)
        self.assertEqual(len(mc_rosters), 10)
        
        # Check each roster
        for roster in mc_rosters:
            self.assertLessEqual(roster["num_countries"], 10)
            self.assertLessEqual(roster["total_cost"], 100)
    
    def test_get_risk_aware_rosters(self):
        """Test risk-aware roster generation."""
        uncertain_predictions = self.predictor.predict_with_uncertainty(
            self.df, target_year=2026, n_simulations=10
        )
        uncertain_totals = self.predictor.aggregate_to_country_totals(uncertain_predictions)
        
        # Add required columns
        for percentile in [25, 50, 75]:
            col_name = f"P{percentile}_Points"
            p_agg = uncertain_predictions.groupby("Country")[col_name].sum().reset_index()
            p_agg.columns = ["Country", f"Total_P{percentile}"]
            uncertain_totals = uncertain_totals.merge(p_agg, on="Country")
        
        country_std = uncertain_predictions.groupby("Country")["Std_Points"].apply(
            lambda x: np.sqrt((x ** 2).sum())
        ).reset_index()
        country_std.columns = ["Country", "Total_Std"]
        uncertain_totals = uncertain_totals.merge(country_std, on="Country")
        
        uncertain_totals.rename(columns={
            "Total_Points": "Mean_Points",
            "Total_P25": "P25_Points",
            "Total_P50": "P50_Points",
            "Total_P75": "P75_Points",
            "Total_Std": "Std_Points"
        }, inplace=True)
        
        rosters = self.optimizer.get_risk_aware_rosters(
            uncertain_totals, self.country_costs, n_rosters=3
        )
        
        self.assertIsInstance(rosters, list)
        self.assertGreater(len(rosters), 0)
        
        # Check each roster has a strategy
        for roster in rosters:
            self.assertIn("strategy", roster)


class TestBacktester(unittest.TestCase):
    """Test backtesting framework."""
    
    def setUp(self):
        """Set up test data."""
        self.df = load_historical_data()
        self.backtester = Backtester(lookback_olympics=6, max_countries=10, max_budget=100)
    
    def test_backtest_predictions(self):
        """Test prediction backtesting."""
        # Test on recent years only
        results = self.backtester.backtest_predictions(self.df, test_years=[2022])
        
        self.assertIsInstance(results, pd.DataFrame)
        if len(results) > 0:
            self.assertIn("Year", results.columns)
            self.assertIn("Country", results.columns)
            self.assertIn("Total_Points", results.columns)
            self.assertIn("Actual_Points", results.columns)
    
    def test_backtest_optimizer(self):
        """Test optimizer backtesting."""
        # Test on recent years only
        results = self.backtester.backtest_optimizer(self.df, test_years=[2022])
        
        self.assertIsInstance(results, list)
        if len(results) > 0:
            result = results[0]
            self.assertIn("year", result)
            self.assertIn("predicted_points", result)
            self.assertIn("actual_points", result)
            self.assertIn("efficiency", result)
            
            # Check efficiency is between 0 and 1
            self.assertGreaterEqual(result["efficiency"], 0)
            self.assertLessEqual(result["efficiency"], 1)


if __name__ == "__main__":
    unittest.main()
