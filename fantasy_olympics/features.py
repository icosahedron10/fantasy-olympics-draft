"""
Feature engineering module for Winter Olympics predictions.

Creates lagged features from historical Olympics data.
Feature names match those expected by the trained XGBoost model.
"""

import pandas as pd
import numpy as np


# Host countries by year
HOST_COUNTRIES = {
    1994: "NOR",  # Lillehammer
    1998: "JPN",  # Nagano
    2002: "USA",  # Salt Lake City
    2006: "ITA",  # Turin
    2010: "CAN",  # Vancouver
    2014: "RUS",  # Sochi
    2018: "KOR",  # PyeongChang
    2022: "CHN",  # Beijing
    2026: "ITA",  # Milan-Cortina
}


class FeatureEngineer:
    """
    Feature engineering for Olympics prediction.

    Creates lagged features, rolling statistics, trends, and context features.
    """

    def __init__(self, lookback_olympics=6):
        """
        Initialize feature engineer.

        Args:
            lookback_olympics: Number of past Olympics to use for features (default: 6)
        """
        self.lookback_olympics = lookback_olympics

    def create_features(self, df):
        """
        Create features for each (year, country, category) combination.

        Args:
            df: DataFrame with columns [Year, Country, Category, Points]
                (can also include Gold, Silver, Bronze)

        Returns:
            pd.DataFrame: DataFrame with engineered features
        """
        # Normalize column names (handle both cases)
        df = df.copy()
        col_map = {
            "year": "Year", "noc": "Country", "category": "Category",
            "points": "Points", "gold_count": "Gold", "silver_count": "Silver",
            "bronze_count": "Bronze"
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

        # Sort by year
        df = df.sort_values("Year")

        # Get unique years
        years = sorted(df["Year"].unique())

        features_list = []

        for year in years:
            # Get historical data up to but not including current year
            historical = df[df["Year"] < year]

            if len(historical) == 0:
                continue

            # Get current year combinations
            current = df[df["Year"] == year][["Country", "Category"]].drop_duplicates()

            for _, row in current.iterrows():
                country = row["Country"]
                category = row["Category"]

                features = self._create_features_for_entry(
                    historical, year, country, category, df
                )
                features_list.append(features)

        result = pd.DataFrame(features_list)

        # Ensure consistent column order
        meta_cols = ["Year", "Country", "Category"]
        feature_cols = [c for c in result.columns if c not in meta_cols]
        return result[meta_cols + sorted(feature_cols)]

    def _create_features_for_entry(self, historical, year, country, category, full_df):
        """
        Create features for a single (year, country, category) entry.

        Feature names match the trained model's expected inputs.
        """
        features = {
            "Year": year,
            "Country": country,
            "Category": category,
        }

        # Host country indicator
        host = HOST_COUNTRIES.get(year, "")
        features["is_host_country"] = 1 if country == host else 0

        # Get country-category specific history
        cc_history = historical[
            (historical["Country"] == country) &
            (historical["Category"] == category)
        ].sort_values("Year", ascending=False)

        # Lagged features (last 3 Olympics)
        for lag in range(1, 4):
            if len(cc_history) >= lag:
                row = cc_history.iloc[lag - 1]
                features[f"points_lag{lag}"] = row["Points"]
                if lag == 1:
                    features["gold_lag1"] = row.get("Gold", 0)
                    features["silver_lag1"] = row.get("Silver", 0)
                    features["bronze_lag1"] = row.get("Bronze", 0)
            else:
                features[f"points_lag{lag}"] = 0
                if lag == 1:
                    features["gold_lag1"] = 0
                    features["silver_lag1"] = 0
                    features["bronze_lag1"] = 0

        # Rolling statistics (2 and 3 Olympics)
        cc_points = cc_history["Points"].values

        if len(cc_points) >= 2:
            features["points_roll2_mean"] = cc_points[:2].mean()
            features["points_roll2_sum"] = cc_points[:2].sum()
        else:
            features["points_roll2_mean"] = cc_points[0] if len(cc_points) > 0 else 0
            features["points_roll2_sum"] = cc_points[0] if len(cc_points) > 0 else 0

        if len(cc_points) >= 3:
            features["points_roll3_mean"] = cc_points[:3].mean()
            features["points_roll3_sum"] = cc_points[:3].sum()
        else:
            features["points_roll3_mean"] = cc_points.mean() if len(cc_points) > 0 else 0
            features["points_roll3_sum"] = cc_points.sum() if len(cc_points) > 0 else 0

        # Trend features
        if len(cc_points) >= 2:
            features["points_trend_12"] = cc_points[0] - cc_points[1]
        else:
            features["points_trend_12"] = 0

        if len(cc_points) >= 3:
            features["points_trend_23"] = cc_points[1] - cc_points[2]
            features["points_accel"] = features["points_trend_12"] - features["points_trend_23"]
        else:
            features["points_trend_23"] = 0
            features["points_accel"] = 0

        # Non-zero participation
        features["nonzero_lag1"] = 1 if len(cc_points) > 0 and cc_points[0] > 0 else 0
        features["nonzero_roll3"] = sum(1 for p in cc_points[:3] if p > 0)

        # Country-level aggregates
        country_history = historical[historical["Country"] == country]
        if len(country_history) > 0:
            # Current total (most recent year)
            latest_year = country_history["Year"].max()
            country_latest = country_history[country_history["Year"] == latest_year]
            features["country_points_total"] = country_latest["Points"].sum()

            # Lagged country totals
            years_desc = sorted(country_history["Year"].unique(), reverse=True)
            for i, lag in enumerate([1, 2, 3], 1):
                if len(years_desc) >= i:
                    y = years_desc[i-1]
                    features[f"country_points_total_lag{lag}"] = \
                        country_history[country_history["Year"] == y]["Points"].sum()
                else:
                    features[f"country_points_total_lag{lag}"] = 0
        else:
            features["country_points_total"] = 0
            for lag in [1, 2, 3]:
                features[f"country_points_total_lag{lag}"] = 0

        # Category share (country's share of category points)
        if len(cc_points) > 0 and features["country_points_total"] > 0:
            features["category_share_lag1"] = cc_points[0] / features["country_points_total"]
        else:
            features["category_share_lag1"] = 0

        if features["points_roll3_sum"] > 0:
            # Average category share over last 3
            country_roll3 = sum(features.get(f"country_points_total_lag{i}", 0) for i in [1, 2, 3])
            if country_roll3 > 0:
                features["category_share_roll3"] = features["points_roll3_sum"] / country_roll3
            else:
                features["category_share_roll3"] = 0
        else:
            features["category_share_roll3"] = 0

        # Category-level aggregates (all countries in this category)
        category_history = historical[historical["Category"] == category]
        if len(category_history) > 0:
            latest_year = category_history["Year"].max()
            features["category_total_points"] = \
                category_history[category_history["Year"] == latest_year]["Points"].sum()

            years_desc = sorted(category_history["Year"].unique(), reverse=True)
            for i, lag in enumerate([1, 2, 3], 1):
                if len(years_desc) >= i:
                    y = years_desc[i-1]
                    features[f"category_total_points_lag{lag}"] = \
                        category_history[category_history["Year"] == y]["Points"].sum()
                else:
                    features[f"category_total_points_lag{lag}"] = 0
        else:
            features["category_total_points"] = 0
            for lag in [1, 2, 3]:
                features[f"category_total_points_lag{lag}"] = 0

        return features

    def prepare_training_data(self, df):
        """
        Prepare training data with features and target.

        Args:
            df: Original DataFrame with medal counts

        Returns:
            tuple: (X_features, y_target, metadata)
        """
        # Create features
        features_df = self.create_features(df)

        if len(features_df) == 0:
            return None, None, None

        # Normalize column names for merge
        df_norm = df.copy()
        col_map = {
            "year": "Year", "noc": "Country", "category": "Category",
            "points": "Points"
        }
        df_norm = df_norm.rename(columns={k: v for k, v in col_map.items() if k in df_norm.columns})

        # Merge with actual values
        merged = features_df.merge(
            df_norm[["Year", "Country", "Category", "Points"]],
            on=["Year", "Country", "Category"],
            how="left"
        )

        # Separate features, target, and metadata
        metadata_cols = ["Year", "Country", "Category"]
        feature_cols = [col for col in merged.columns
                       if col not in metadata_cols + ["Points"]]

        X = merged[feature_cols]
        y = merged["Points"]
        metadata = merged[metadata_cols]

        return X, y, metadata
