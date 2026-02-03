"""
Feature engineering module for Winter Olympics predictions.

Creates lagged features from historical Olympics data (last 6 Olympics).
"""

import pandas as pd
import numpy as np


class FeatureEngineer:
    """
    Feature engineering for Olympics prediction.
    
    Creates lagged features (1-6 Olympics back), rolling statistics,
    and category-specific features.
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
            
        Returns:
            pd.DataFrame: DataFrame with engineered features
        """
        # Sort by year to ensure proper ordering
        df = df.sort_values("Year").copy()
        
        # Get unique years
        years = sorted(df["Year"].unique())
        
        features_list = []
        
        for year in years:
            # Get historical data up to but not including current year
            historical = df[df["Year"] < year]
            
            if len(historical) == 0:
                continue
                
            # Get current year combinations to predict
            current = df[df["Year"] == year][["Country", "Category"]].drop_duplicates()
            
            for _, row in current.iterrows():
                country = row["Country"]
                category = row["Category"]
                
                features = self._create_features_for_entry(
                    historical, year, country, category
                )
                features_list.append(features)
        
        return pd.DataFrame(features_list)
    
    def _create_features_for_entry(self, historical, year, country, category):
        """
        Create features for a single (year, country, category) entry.
        
        Args:
            historical: Historical data before target year
            year: Target year
            country: Target country
            category: Target category
            
        Returns:
            dict: Feature dictionary
        """
        features = {
            "Year": year,
            "Country": country,
            "Category": category,
        }
        
        # Get country-category specific history
        cc_history = historical[
            (historical["Country"] == country) & 
            (historical["Category"] == category)
        ].sort_values("Year", ascending=False)
        
        # Lagged features (last N olympics)
        for lag in range(1, self.lookback_olympics + 1):
            if len(cc_history) >= lag:
                features[f"lag_{lag}_points"] = cc_history.iloc[lag - 1]["Points"]
                features[f"lag_{lag}_gold"] = cc_history.iloc[lag - 1]["Gold"]
                features[f"lag_{lag}_silver"] = cc_history.iloc[lag - 1]["Silver"]
                features[f"lag_{lag}_bronze"] = cc_history.iloc[lag - 1]["Bronze"]
            else:
                features[f"lag_{lag}_points"] = 0
                features[f"lag_{lag}_gold"] = 0
                features[f"lag_{lag}_silver"] = 0
                features[f"lag_{lag}_bronze"] = 0
        
        # Rolling statistics
        if len(cc_history) > 0:
            features["mean_points"] = cc_history["Points"].mean()
            features["max_points"] = cc_history["Points"].max()
            features["min_points"] = cc_history["Points"].min()
            features["std_points"] = cc_history["Points"].std() if len(cc_history) > 1 else 0
            features["trend_points"] = self._calculate_trend(cc_history["Points"])
        else:
            features["mean_points"] = 0
            features["max_points"] = 0
            features["min_points"] = 0
            features["std_points"] = 0
            features["trend_points"] = 0
        
        # Country-level features (across all categories)
        country_history = historical[
            historical["Country"] == country
        ].sort_values("Year", ascending=False)
        
        if len(country_history) > 0:
            # Get last Olympics performance
            last_year = country_history["Year"].max()
            last_olympics = country_history[country_history["Year"] == last_year]
            features["country_total_last_olympics"] = last_olympics["Points"].sum()
            features["country_categories_last_olympics"] = len(last_olympics)
        else:
            features["country_total_last_olympics"] = 0
            features["country_categories_last_olympics"] = 0
        
        # Category-level features (across all countries)
        category_history = historical[
            historical["Category"] == category
        ]
        
        if len(category_history) > 0:
            features["category_avg_points"] = category_history["Points"].mean()
            features["category_max_points"] = category_history["Points"].max()
        else:
            features["category_avg_points"] = 0
            features["category_max_points"] = 0
        
        return features
    
    def _calculate_trend(self, series):
        """
        Calculate linear trend of a series.
        
        Args:
            series: pandas Series
            
        Returns:
            float: Trend coefficient (positive = increasing, negative = decreasing)
        """
        if len(series) < 2:
            return 0
        
        x = np.arange(len(series))
        y = series.values
        
        # Simple linear regression
        x_mean = x.mean()
        y_mean = y.mean()
        
        numerator = ((x - x_mean) * (y - y_mean)).sum()
        denominator = ((x - x_mean) ** 2).sum()
        
        if denominator == 0:
            return 0
        
        slope = numerator / denominator
        return slope
    
    def prepare_training_data(self, df):
        """
        Prepare training data with features and target.
        
        Args:
            df: Original DataFrame with medal counts
            
        Returns:
            tuple: (X_features, y_target, metadata)
                   X_features: Feature matrix
                   y_target: Target variable (Points)
                   metadata: DataFrame with Year, Country, Category
        """
        # Create features
        features_df = self.create_features(df)
        
        if len(features_df) == 0:
            return None, None, None
        
        # Merge with actual values
        merged = features_df.merge(
            df[["Year", "Country", "Category", "Points"]],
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
