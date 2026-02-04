"""
Placement-based predictor for Winter Olympics fantasy draft.

Predicts placement distributions (mean, std) and entry counts, then uses
Monte Carlo simulation to convert to point distributions. This captures
the inherent randomness in Olympic results better than direct point prediction.
"""

import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb

from .placement_data import (
    build_placement_panel,
    load_placement_data,
    placement_to_points_monte_carlo,
    SPORT_TO_CATEGORY,
)


# Host countries by year
HOST_COUNTRIES = {
    1994: "NOR",
    1998: "JPN",
    2002: "USA",
    2006: "ITA",
    2010: "CAN",
    2014: "RUS",
    2018: "KOR",
    2022: "CHN",
    2026: "ITA",
}


class PlacementPredictor:
    """
    Predicts placement distributions and converts to points via Monte Carlo.

    Trains separate models for:
    - placement_mean: Expected average placement
    - placement_std: Expected placement variability
    - entry_count: Expected number of entries

    Then uses Monte Carlo simulation to convert predictions to point distributions.
    """

    def __init__(self, lookback_olympics=6, random_state=42):
        """
        Initialize predictor.

        Args:
            lookback_olympics: Number of past Olympics for feature engineering
            random_state: Random seed for reproducibility
        """
        self.lookback_olympics = lookback_olympics
        self.random_state = random_state

        self.model_placement_mean = None
        self.model_placement_std = None
        self.model_entry_count = None
        self.feature_names = None

    def _create_features(self, panel, target_year=None):
        """
        Create features for placement prediction.

        Args:
            panel: Placement panel DataFrame
            target_year: If provided, only create features for this year

        Returns:
            pd.DataFrame: Features with metadata columns
        """
        panel = panel.copy()
        years = sorted(panel["year"].unique())

        if target_year:
            years = [target_year]

        features_list = []

        for year in years:
            historical = panel[panel["year"] < year]
            if len(historical) == 0:
                continue

            current = panel[panel["year"] == year][["noc", "category"]].drop_duplicates()

            for _, row in current.iterrows():
                noc = row["noc"]
                category = row["category"]

                features = self._create_entry_features(historical, year, noc, category)
                features_list.append(features)

        return pd.DataFrame(features_list)

    def _create_entry_features(self, historical, year, noc, category):
        """
        Create features for a single (year, noc, category) entry.
        """
        features = {
            "year": year,
            "noc": noc,
            "category": category,
        }

        # Host country indicator
        features["is_host"] = 1 if noc == HOST_COUNTRIES.get(year, "") else 0

        # Get noc-category history
        nc_hist = historical[
            (historical["noc"] == noc) & (historical["category"] == category)
        ].sort_values("year", ascending=False)

        # Lagged placement features
        for lag in range(1, 4):
            if len(nc_hist) >= lag:
                row = nc_hist.iloc[lag - 1]
                features[f"placement_mean_lag{lag}"] = row["placement_mean"]
                features[f"placement_std_lag{lag}"] = row["placement_std"]
                features[f"entry_count_lag{lag}"] = row["entry_count"]
                features[f"points_lag{lag}"] = row["points"]
            else:
                features[f"placement_mean_lag{lag}"] = np.nan
                features[f"placement_std_lag{lag}"] = np.nan
                features[f"entry_count_lag{lag}"] = 0
                features[f"points_lag{lag}"] = 0

        # Rolling statistics (last 2-3 Olympics)
        if len(nc_hist) >= 2:
            features["placement_mean_roll2"] = nc_hist.iloc[:2]["placement_mean"].mean()
            features["entry_count_roll2"] = nc_hist.iloc[:2]["entry_count"].mean()
        else:
            features["placement_mean_roll2"] = features.get("placement_mean_lag1", np.nan)
            features["entry_count_roll2"] = features.get("entry_count_lag1", 0)

        if len(nc_hist) >= 3:
            features["placement_mean_roll3"] = nc_hist.iloc[:3]["placement_mean"].mean()
            features["entry_count_roll3"] = nc_hist.iloc[:3]["entry_count"].mean()
            features["points_roll3"] = nc_hist.iloc[:3]["points"].sum()
        else:
            features["placement_mean_roll3"] = nc_hist["placement_mean"].mean() if len(nc_hist) > 0 else np.nan
            features["entry_count_roll3"] = nc_hist["entry_count"].mean() if len(nc_hist) > 0 else 0
            features["points_roll3"] = nc_hist["points"].sum() if len(nc_hist) > 0 else 0

        # Trend (improvement in placement = negative trend is good)
        if len(nc_hist) >= 2:
            p1 = nc_hist.iloc[0]["placement_mean"]
            p2 = nc_hist.iloc[1]["placement_mean"]
            if pd.notna(p1) and pd.notna(p2):
                features["placement_trend"] = p1 - p2  # Negative = improving
            else:
                features["placement_trend"] = 0
        else:
            features["placement_trend"] = 0

        # Participation indicator
        features["participated_lag1"] = 1 if len(nc_hist) > 0 and nc_hist.iloc[0]["entry_count"] > 0 else 0
        features["participated_any"] = 1 if len(nc_hist) > 0 and nc_hist["entry_count"].sum() > 0 else 0

        # Country-level aggregates
        country_hist = historical[historical["noc"] == noc]
        if len(country_hist) > 0:
            latest_year = country_hist["year"].max()
            latest = country_hist[country_hist["year"] == latest_year]
            features["country_total_entries"] = latest["entry_count"].sum()
            features["country_total_points"] = latest["points"].sum()
            features["country_categories"] = (latest["entry_count"] > 0).sum()
        else:
            features["country_total_entries"] = 0
            features["country_total_points"] = 0
            features["country_categories"] = 0

        # Category-level aggregates
        category_hist = historical[historical["category"] == category]
        if len(category_hist) > 0:
            latest_year = category_hist["year"].max()
            latest = category_hist[category_hist["year"] == latest_year]
            features["category_avg_placement"] = latest["placement_mean"].mean()
            features["category_total_entries"] = latest["entry_count"].sum()
        else:
            features["category_avg_placement"] = np.nan
            features["category_total_entries"] = 0

        return features

    def train(self, panel=None, validation_split=0.2):
        """
        Train placement prediction models.

        Args:
            panel: Placement panel (loads default if not provided)
            validation_split: Fraction for validation

        Returns:
            dict: Training metrics
        """
        if panel is None:
            panel = build_placement_panel()

        # Create features
        features_df = self._create_features(panel)

        # Merge with targets
        merged = features_df.merge(
            panel[["year", "noc", "category", "placement_mean", "placement_std", "entry_count"]],
            on=["year", "noc", "category"],
            how="left"
        )

        # Prepare feature matrix
        metadata_cols = ["year", "noc", "category"]
        target_cols = ["placement_mean", "placement_std", "entry_count"]
        feature_cols = [c for c in merged.columns if c not in metadata_cols + target_cols]

        self.feature_names = feature_cols
        X = merged[feature_cols].copy()

        # Fill NaN features with -1 (indicator of no history)
        X = X.fillna(-1)

        metrics = {}

        # Train placement_mean model (only for rows with valid placements)
        # Hyperparameters tuned via time-series CV (see models/placement_placement_mean_best_params.json)
        valid_mean = merged["placement_mean"].notna()
        if valid_mean.sum() > 0:
            X_mean = X[valid_mean]
            y_mean = merged.loc[valid_mean, "placement_mean"]

            self.model_placement_mean = xgb.XGBRegressor(
                objective="reg:squarederror",
                max_depth=3,
                learning_rate=0.1,
                n_estimators=50,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=5,
                reg_alpha=0,
                reg_lambda=1.0,
                random_state=self.random_state,
            )
            self.model_placement_mean.fit(X_mean, y_mean, verbose=False)

            pred = self.model_placement_mean.predict(X_mean)
            metrics["placement_mean_rmse"] = np.sqrt(np.mean((y_mean - pred) ** 2))

        # Train placement_std model
        valid_std = merged["placement_std"].notna() & (merged["placement_std"] > 0)
        if valid_std.sum() > 0:
            X_std = X[valid_std]
            y_std = merged.loc[valid_std, "placement_std"]

            self.model_placement_std = xgb.XGBRegressor(
                objective="reg:squarederror",
                max_depth=3,
                learning_rate=0.1,
                n_estimators=50,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=5,
                reg_alpha=0,
                reg_lambda=1.0,
                random_state=self.random_state,
            )
            self.model_placement_std.fit(X_std, y_std, verbose=False)

            pred = self.model_placement_std.predict(X_std)
            metrics["placement_std_rmse"] = np.sqrt(np.mean((y_std - pred) ** 2))

        # Train entry_count model
        # Hyperparameters tuned via time-series CV (see models/placement_entry_count_best_params.json)
        y_entries = merged["entry_count"].fillna(0)
        self.model_entry_count = xgb.XGBRegressor(
            objective="reg:squarederror",
            max_depth=3,
            learning_rate=0.1,
            n_estimators=50,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0,
            reg_lambda=1.0,
            random_state=self.random_state,
        )
        self.model_entry_count.fit(X, y_entries, verbose=False)

        pred = self.model_entry_count.predict(X)
        metrics["entry_count_rmse"] = np.sqrt(np.mean((y_entries - pred) ** 2))

        return metrics

    def predict(self, panel, target_year, n_mc_samples=1000):
        """
        Predict placement distributions and convert to points via Monte Carlo.

        Args:
            panel: Historical placement panel
            target_year: Year to predict
            n_mc_samples: Number of Monte Carlo samples

        Returns:
            pd.DataFrame: Predictions with point distributions
        """
        if self.model_placement_mean is None:
            raise ValueError("Model not trained. Call train() first.")

        # Filter to historical data
        historical = panel[panel["year"] < target_year]

        # Get countries and categories to predict
        nocs = historical["noc"].unique()
        categories = historical["category"].dropna().unique()

        # Create prediction entries
        pred_entries = []
        for noc in nocs:
            for category in categories:
                pred_entries.append({"year": target_year, "noc": noc, "category": category})

        pred_panel = pd.concat([historical, pd.DataFrame(pred_entries)], ignore_index=True)

        # Create features for target year
        features_df = self._create_features(pred_panel, target_year=target_year)
        X = features_df[self.feature_names].fillna(-1)

        # Predict placement distributions
        pred_mean = self.model_placement_mean.predict(X)
        pred_std = self.model_placement_std.predict(X) if self.model_placement_std else np.ones(len(X)) * 5
        pred_entries = np.maximum(0, np.round(self.model_entry_count.predict(X))).astype(int)

        # Ensure reasonable bounds
        pred_mean = np.clip(pred_mean, 1, 50)
        pred_std = np.clip(pred_std, 1, 20)

        # Build results DataFrame
        results = features_df[["year", "noc", "category"]].copy()
        results["pred_placement_mean"] = pred_mean
        results["pred_placement_std"] = pred_std
        results["pred_entry_count"] = pred_entries

        # Run Monte Carlo for each row
        mc_results = []
        rng = np.random.default_rng(self.random_state)

        for _, row in results.iterrows():
            if row["pred_entry_count"] == 0:
                mc_results.append({
                    "mean_points": 0, "std_points": 0,
                    "p20_points": 0, "p50_points": 0, "p80_points": 0
                })
                continue

            points = placement_to_points_monte_carlo(
                row["pred_placement_mean"],
                row["pred_placement_std"],
                row["pred_entry_count"],
                n_samples=n_mc_samples,
                random_state=rng
            )

            mc_results.append({
                "mean_points": points.mean(),
                "std_points": points.std(),
                "p20_points": np.percentile(points, 20),
                "p50_points": np.percentile(points, 50),
                "p80_points": np.percentile(points, 80),
            })

        mc_df = pd.DataFrame(mc_results)
        results = pd.concat([results.reset_index(drop=True), mc_df], axis=1)

        return results

    def predict_country_totals(self, panel, target_year, n_mc_samples=1000):
        """
        Predict country-level point totals with uncertainty.

        Args:
            panel: Historical placement panel
            target_year: Year to predict
            n_mc_samples: Number of Monte Carlo samples

        Returns:
            pd.DataFrame: Country totals with uncertainty
        """
        # Get category-level predictions
        category_preds = self.predict(panel, target_year, n_mc_samples=n_mc_samples)

        # Aggregate to country level
        # For correlated simulation, we need to run MC at country level
        country_results = []
        rng = np.random.default_rng(self.random_state)

        for noc in category_preds["noc"].unique():
            noc_data = category_preds[category_preds["noc"] == noc]

            # Run single Monte Carlo for entire country
            points = placement_to_points_monte_carlo(
                noc_data["pred_placement_mean"].values,
                noc_data["pred_placement_std"].values,
                noc_data["pred_entry_count"].values,
                n_samples=n_mc_samples,
                random_state=rng
            )

            country_results.append({
                "year": target_year,
                "noc": noc,
                "total_entries": noc_data["pred_entry_count"].sum(),
                "mean_points": points.mean(),
                "std_points": points.std(),
                "p20_points": np.percentile(points, 20),
                "p50_points": np.percentile(points, 50),
                "p80_points": np.percentile(points, 80),
            })

        return pd.DataFrame(country_results).sort_values("mean_points", ascending=False)

    def save_models(self, output_dir):
        """Save trained models to directory."""
        os.makedirs(output_dir, exist_ok=True)

        if self.model_placement_mean:
            self.model_placement_mean.save_model(os.path.join(output_dir, "placement_mean.json"))
        if self.model_placement_std:
            self.model_placement_std.save_model(os.path.join(output_dir, "placement_std.json"))
        if self.model_entry_count:
            self.model_entry_count.save_model(os.path.join(output_dir, "entry_count.json"))

        metadata = {
            "feature_names": self.feature_names,
            "lookback_olympics": self.lookback_olympics,
        }
        with open(os.path.join(output_dir, "placement_predictor_metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

    def load_models(self, input_dir):
        """Load trained models from directory."""
        with open(os.path.join(input_dir, "placement_predictor_metadata.json")) as f:
            metadata = json.load(f)

        self.feature_names = metadata["feature_names"]
        self.lookback_olympics = metadata["lookback_olympics"]

        mean_path = os.path.join(input_dir, "placement_mean.json")
        if os.path.exists(mean_path):
            self.model_placement_mean = xgb.XGBRegressor()
            self.model_placement_mean.load_model(mean_path)

        std_path = os.path.join(input_dir, "placement_std.json")
        if os.path.exists(std_path):
            self.model_placement_std = xgb.XGBRegressor()
            self.model_placement_std.load_model(std_path)

        entries_path = os.path.join(input_dir, "entry_count.json")
        if os.path.exists(entries_path):
            self.model_entry_count = xgb.XGBRegressor()
            self.model_entry_count.load_model(entries_path)


if __name__ == "__main__":
    print("Training placement predictor...")
    predictor = PlacementPredictor(random_state=42)
    metrics = predictor.train()

    print("\nTraining metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.3f}")

    print("\nPredicting 2022 (validation)...")
    panel = build_placement_panel()
    country_preds = predictor.predict_country_totals(panel, target_year=2022, n_mc_samples=5000)

    # Compare to actuals
    actual_2022 = panel[panel["year"] == 2022].groupby("noc")["points"].sum().reset_index()
    actual_2022.columns = ["noc", "actual_points"]

    comparison = country_preds.merge(actual_2022, on="noc", how="left")
    comparison["error"] = comparison["mean_points"] - comparison["actual_points"].fillna(0)

    print("\nTop 10 predictions vs actuals for 2022:")
    print(comparison[["noc", "mean_points", "std_points", "actual_points", "error"]].head(10).to_string())

    print("\nPrediction error metrics:")
    valid = comparison[comparison["actual_points"].notna()]
    rmse = np.sqrt((valid["error"] ** 2).mean())
    mae = valid["error"].abs().mean()
    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAE: {mae:.2f}")
