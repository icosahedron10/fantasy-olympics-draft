"""
XGBoost predictor for Winter Olympics medal predictions.

Predicts fantasy points at (year, country, category) level.
Supports both point estimates and quantile regression for uncertainty.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from .features import FeatureEngineer
from .data import load_historical_data


# Default quantiles for uncertainty estimation
DEFAULT_QUANTILES = [0.2, 0.5, 0.8]


class OlympicsPredictor:
    """
    XGBoost-based predictor for Winter Olympics fantasy points.
    
    Predicts at (year, country, category) level, then aggregates to country totals.
    """
    
    def __init__(self, lookback_olympics=6, random_state=42):
        """
        Initialize predictor.

        Args:
            lookback_olympics: Number of past Olympics to use for features
            random_state: Random seed for reproducibility
        """
        self.lookback_olympics = lookback_olympics
        self.random_state = random_state
        self.feature_engineer = FeatureEngineer(lookback_olympics)
        self.model = None
        self.quantile_models = {}  # Maps quantile -> trained model
        self.feature_names = None
        
    def train(self, df, validation_split=0.2, **xgb_params):
        """
        Train XGBoost model on historical data.
        
        Args:
            df: DataFrame with historical Olympics data
            validation_split: Fraction of data to use for validation
            **xgb_params: Additional parameters for XGBoost
            
        Returns:
            dict: Training metrics
        """
        # Prepare features
        X, y, metadata = self.feature_engineer.prepare_training_data(df)
        
        if X is None or len(X) == 0:
            raise ValueError("No training data available")
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Split into train and validation
        if validation_split > 0:
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=validation_split, random_state=self.random_state
            )
        else:
            X_train, X_val = X, X
            y_train, y_val = y, y
        
        # XGBoost parameters tuned via time-series CV (see models/points_best_params.json)
        default_params = {
            "objective": "reg:squarederror",
            "max_depth": 3,
            "learning_rate": 0.05,
            "n_estimators": 150,
            "subsample": 1.0,
            "colsample_bytree": 0.7,
            "min_child_weight": 5,
            "reg_alpha": 1.0,
            "reg_lambda": 1.0,
            "random_state": self.random_state,
        }
        default_params.update(xgb_params)
        
        # Train model
        self.model = xgb.XGBRegressor(**default_params)
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        
        # Calculate metrics
        train_pred = self.model.predict(X_train)
        val_pred = self.model.predict(X_val)
        
        metrics = {
            "train_rmse": np.sqrt(np.mean((y_train - train_pred) ** 2)),
            "val_rmse": np.sqrt(np.mean((y_val - val_pred) ** 2)),
            "train_mae": np.mean(np.abs(y_train - train_pred)),
            "val_mae": np.mean(np.abs(y_val - val_pred)),
        }
        
        return metrics

    def train_quantile_models(self, df, quantiles=None, **xgb_params):
        """
        Train XGBoost quantile regression models for uncertainty estimation.

        Args:
            df: DataFrame with historical Olympics data
            quantiles: List of quantiles to train (default: [0.2, 0.5, 0.8])
            **xgb_params: Additional parameters for XGBoost

        Returns:
            dict: Training metrics for each quantile
        """
        if quantiles is None:
            quantiles = DEFAULT_QUANTILES

        # Prepare features (reuse from main model if already trained)
        X, y, metadata = self.feature_engineer.prepare_training_data(df)

        if X is None or len(X) == 0:
            raise ValueError("No training data available")

        # Store feature names
        self.feature_names = X.columns.tolist()

        # XGBoost parameters tuned via time-series CV (see models/points_best_params.json)
        default_params = {
            "objective": "reg:quantileerror",
            "max_depth": 3,
            "learning_rate": 0.05,
            "n_estimators": 150,
            "subsample": 1.0,
            "colsample_bytree": 0.7,
            "min_child_weight": 5,
            "reg_alpha": 1.0,
            "reg_lambda": 1.0,
            "random_state": self.random_state,
        }
        default_params.update(xgb_params)

        metrics = {}

        for q in quantiles:
            # Set quantile alpha
            params = default_params.copy()
            params["quantile_alpha"] = q

            # Train model
            model = xgb.XGBRegressor(**params)
            model.fit(X, y, verbose=False)

            self.quantile_models[q] = model

            # Calculate pinball loss for this quantile
            predictions = model.predict(X)
            errors = y - predictions
            pinball_loss = np.mean(
                np.where(errors >= 0, q * errors, (q - 1) * errors)
            )

            metrics[f"q{int(q*100)}_pinball_loss"] = pinball_loss

        return metrics

    def predict(self, df, target_year, countries=None, categories=None):
        """
        Predict fantasy points for target year.
        
        Args:
            df: Historical data up to (but not including) target year
            target_year: Year to predict
            countries: List of countries to predict for (None = all)
            categories: List of categories to predict for (None = all)
            
        Returns:
            pd.DataFrame: Predictions with columns [Year, Country, Category, Predicted_Points]
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Filter data to before target year
        historical = df[df["Year"] < target_year].copy()
        
        if len(historical) == 0:
            raise ValueError(f"No historical data before year {target_year}")
        
        # Determine countries and categories
        if countries is None:
            countries = historical["Country"].unique()
        if categories is None:
            categories = historical["Category"].unique()
        
        # Create prediction dataset
        pred_data = []
        for country in countries:
            for category in categories:
                pred_data.append({
                    "Year": target_year,
                    "Country": country,
                    "Category": category,
                    "Points": 0  # Placeholder
                })
        
        pred_df = pd.DataFrame(pred_data)
        
        # Create features
        features_df = self.feature_engineer.create_features(
            pd.concat([historical, pred_df], ignore_index=True)
        )
        
        # Filter to target year
        target_features = features_df[features_df["Year"] == target_year]
        
        # Ensure feature alignment
        X_pred = target_features[self.feature_names]
        
        # Make predictions
        predictions = self.model.predict(X_pred)
        
        # Create results dataframe
        results = target_features[["Year", "Country", "Category"]].copy()
        results["Predicted_Points"] = np.maximum(0, predictions)  # No negative points
        
        return results
    
    def predict_with_uncertainty(self, df, target_year, countries=None,
                                 categories=None, n_simulations=100):
        """
        Predict with uncertainty using quantile regression models.

        If quantile models are trained, uses them for uncertainty estimates.
        Otherwise falls back to Monte Carlo simulation with noise.

        Args:
            df: Historical data
            target_year: Year to predict
            countries: List of countries (None = all)
            categories: List of categories (None = all)
            n_simulations: Number of Monte Carlo simulations (fallback only)

        Returns:
            pd.DataFrame: Predictions with mean, std, and percentiles (P20, P50, P80)
        """
        # Base prediction
        base_pred = self.predict(df, target_year, countries, categories)

        # If quantile models are trained, use them
        if self.quantile_models:
            return self._predict_with_quantile_models(
                df, target_year, countries, categories, base_pred
            )

        # Fallback: Monte Carlo simulation with noise
        np.random.seed(self.random_state)

        simulations = []
        noise_std = 0.5

        for i in range(n_simulations):
            noise = np.random.normal(0, noise_std, len(base_pred))
            sim_points = np.maximum(0, base_pred["Predicted_Points"] + noise)
            simulations.append(sim_points)

        simulations = np.array(simulations)

        results = base_pred[["Year", "Country", "Category"]].copy()
        results["Mean_Points"] = simulations.mean(axis=0)
        results["Std_Points"] = simulations.std(axis=0)
        results["P20_Points"] = np.percentile(simulations, 20, axis=0)
        results["P25_Points"] = np.percentile(simulations, 25, axis=0)
        results["P50_Points"] = np.percentile(simulations, 50, axis=0)
        results["P75_Points"] = np.percentile(simulations, 75, axis=0)
        results["P80_Points"] = np.percentile(simulations, 80, axis=0)

        return results

    def _predict_with_quantile_models(self, df, target_year, countries, categories, base_pred):
        """
        Generate predictions using trained quantile regression models.

        Args:
            df: Historical data
            target_year: Year to predict
            countries: List of countries
            categories: List of categories
            base_pred: Base predictions from point estimate model

        Returns:
            pd.DataFrame: Predictions with quantile estimates
        """
        # Filter data to before target year
        historical = df[df["Year"] < target_year].copy()

        if countries is None:
            countries = historical["Country"].unique()
        if categories is None:
            categories = historical["Category"].unique()

        # Create prediction dataset
        pred_data = []
        for country in countries:
            for category in categories:
                pred_data.append({
                    "Year": target_year,
                    "Country": country,
                    "Category": category,
                    "Points": 0
                })

        pred_df = pd.DataFrame(pred_data)

        # Create features
        features_df = self.feature_engineer.create_features(
            pd.concat([historical, pred_df], ignore_index=True)
        )

        # Filter to target year
        target_features = features_df[features_df["Year"] == target_year]

        # Ensure feature alignment
        X_pred = target_features[self.feature_names]

        # Build results
        results = target_features[["Year", "Country", "Category"]].copy()

        # Add point estimate (mean)
        results["Mean_Points"] = np.maximum(0, base_pred["Predicted_Points"].values)

        # Add quantile predictions
        quantile_preds = {}
        for q, model in self.quantile_models.items():
            preds = np.maximum(0, model.predict(X_pred))
            quantile_preds[q] = preds

        # Map quantiles to column names
        if 0.2 in quantile_preds:
            results["P20_Points"] = quantile_preds[0.2]
        if 0.25 in quantile_preds:
            results["P25_Points"] = quantile_preds[0.25]
        if 0.5 in quantile_preds:
            results["P50_Points"] = quantile_preds[0.5]
        if 0.75 in quantile_preds:
            results["P75_Points"] = quantile_preds[0.75]
        if 0.8 in quantile_preds:
            results["P80_Points"] = quantile_preds[0.8]

        # Estimate std from quantile spread (P80 - P20) / 2.56 approximates std for normal
        if 0.2 in quantile_preds and 0.8 in quantile_preds:
            iqr_80 = quantile_preds[0.8] - quantile_preds[0.2]
            results["Std_Points"] = iqr_80 / 2.56
        else:
            results["Std_Points"] = 0.5  # Default fallback

        return results
    
    def aggregate_to_country_totals(self, predictions):
        """
        Aggregate category-level predictions to country totals.

        Handles both point estimates and uncertainty predictions with quantiles.

        Args:
            predictions: DataFrame with category-level predictions

        Returns:
            pd.DataFrame: Country-level totals with all available metrics
        """
        point_col = "Predicted_Points" if "Predicted_Points" in predictions.columns else "Mean_Points"

        # Build aggregation dict
        agg_dict = {point_col: "sum"}

        # Add quantile columns if present
        quantile_cols = ["P20_Points", "P25_Points", "P50_Points", "P75_Points", "P80_Points"]
        for col in quantile_cols:
            if col in predictions.columns:
                agg_dict[col] = "sum"

        # Aggregate std using quadrature (sqrt of sum of squares)
        if "Std_Points" in predictions.columns:
            agg_dict["Std_Points"] = lambda x: np.sqrt((x ** 2).sum())

        totals = predictions.groupby(["Year", "Country"]).agg(agg_dict).reset_index()

        # Rename main column
        totals = totals.rename(columns={point_col: "Total_Points"})

        return totals
    
    def get_feature_importance(self, top_n=10):
        """
        Get feature importance from trained model.

        Args:
            top_n: Number of top features to return

        Returns:
            pd.DataFrame: Feature importance sorted by gain
        """
        if self.model is None:
            raise ValueError("Model not trained")

        importance = self.model.get_booster().get_score(importance_type="gain")

        importance_df = pd.DataFrame([
            {"Feature": k, "Importance": v}
            for k, v in importance.items()
        ]).sort_values("Importance", ascending=False)

        return importance_df.head(top_n)

    def save_quantile_models(self, output_dir):
        """
        Save quantile models to directory.

        Args:
            output_dir: Directory to save models
        """
        import os
        import json

        os.makedirs(output_dir, exist_ok=True)

        for q, model in self.quantile_models.items():
            model_path = os.path.join(output_dir, f"xgb_quantile_{int(q*100)}.json")
            model.save_model(model_path)

        # Save metadata
        metadata = {
            "quantiles": list(self.quantile_models.keys()),
            "feature_names": self.feature_names,
            "lookback_olympics": self.lookback_olympics
        }
        metadata_path = os.path.join(output_dir, "quantile_models_metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

    def load_quantile_models(self, input_dir):
        """
        Load quantile models from directory.

        Args:
            input_dir: Directory containing saved models
        """
        import os
        import json

        metadata_path = os.path.join(input_dir, "quantile_models_metadata.json")
        with open(metadata_path) as f:
            metadata = json.load(f)

        self.feature_names = metadata["feature_names"]
        self.lookback_olympics = metadata["lookback_olympics"]

        for q in metadata["quantiles"]:
            model_path = os.path.join(input_dir, f"xgb_quantile_{int(q*100)}.json")
            model = xgb.XGBRegressor()
            model.load_model(model_path)
            self.quantile_models[q] = model
