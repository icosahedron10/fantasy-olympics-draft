"""
Data module for Winter Olympics historical medal data.

Provides sample historical data for the last 6 Winter Olympics (2002-2022).
Data includes year, country, category (sport), and medal counts (Gold, Silver, Bronze).
"""

import pandas as pd
import numpy as np


# Historical Winter Olympics data (2002-2022)
# Format: Year, Country, Category, Gold, Silver, Bronze
HISTORICAL_DATA = [
    # 2002 Salt Lake City - Sample data for major countries
    (2002, "Norway", "Cross-Country Skiing", 3, 2, 1),
    (2002, "Norway", "Biathlon", 2, 1, 1),
    (2002, "Norway", "Speed Skating", 1, 2, 0),
    (2002, "Germany", "Biathlon", 1, 2, 2),
    (2002, "Germany", "Luge", 2, 1, 1),
    (2002, "Germany", "Bobsled", 1, 1, 0),
    (2002, "USA", "Snowboarding", 2, 1, 1),
    (2002, "USA", "Figure Skating", 1, 1, 1),
    (2002, "USA", "Alpine Skiing", 0, 1, 2),
    (2002, "Canada", "Short Track", 2, 1, 2),
    (2002, "Canada", "Curling", 0, 1, 0),
    (2002, "Russia", "Figure Skating", 2, 1, 0),
    (2002, "Russia", "Cross-Country Skiing", 1, 1, 2),
    
    # 2006 Turin
    (2006, "Norway", "Cross-Country Skiing", 2, 3, 2),
    (2006, "Norway", "Biathlon", 1, 2, 1),
    (2006, "Norway", "Speed Skating", 1, 0, 1),
    (2006, "Germany", "Biathlon", 2, 1, 1),
    (2006, "Germany", "Luge", 3, 2, 1),
    (2006, "Germany", "Nordic Combined", 1, 1, 0),
    (2006, "USA", "Snowboarding", 1, 2, 1),
    (2006, "USA", "Alpine Skiing", 1, 1, 0),
    (2006, "Canada", "Short Track", 1, 0, 2),
    (2006, "Canada", "Skeleton", 1, 0, 0),
    (2006, "Russia", "Figure Skating", 1, 1, 1),
    (2006, "Russia", "Biathlon", 1, 1, 1),
    
    # 2010 Vancouver
    (2010, "Canada", "Ice Hockey", 2, 0, 0),
    (2010, "Canada", "Short Track", 2, 1, 3),
    (2010, "Canada", "Freestyle Skiing", 2, 1, 0),
    (2010, "Canada", "Skeleton", 1, 0, 0),
    (2010, "Germany", "Biathlon", 1, 1, 2),
    (2010, "Germany", "Luge", 3, 1, 1),
    (2010, "Germany", "Speed Skating", 1, 1, 0),
    (2010, "Norway", "Cross-Country Skiing", 3, 1, 1),
    (2010, "Norway", "Biathlon", 0, 2, 1),
    (2010, "USA", "Snowboarding", 2, 0, 1),
    (2010, "USA", "Alpine Skiing", 2, 0, 1),
    (2010, "USA", "Figure Skating", 1, 1, 0),
    (2010, "Russia", "Figure Skating", 1, 1, 1),
    
    # 2014 Sochi
    (2014, "Russia", "Figure Skating", 3, 2, 1),
    (2014, "Russia", "Short Track", 2, 1, 0),
    (2014, "Russia", "Skeleton", 1, 1, 0),
    (2014, "Russia", "Biathlon", 0, 1, 1),
    (2014, "Norway", "Cross-Country Skiing", 4, 2, 1),
    (2014, "Norway", "Biathlon", 2, 3, 1),
    (2014, "Norway", "Alpine Skiing", 0, 1, 1),
    (2014, "Germany", "Biathlon", 1, 2, 1),
    (2014, "Germany", "Luge", 3, 1, 2),
    (2014, "Germany", "Nordic Combined", 1, 0, 1),
    (2014, "Canada", "Freestyle Skiing", 3, 1, 2),
    (2014, "Canada", "Short Track", 1, 0, 2),
    (2014, "Canada", "Curling", 1, 1, 0),
    (2014, "USA", "Snowboarding", 2, 1, 2),
    (2014, "USA", "Alpine Skiing", 1, 1, 1),
    (2014, "USA", "Freestyle Skiing", 1, 1, 0),
    
    # 2018 PyeongChang
    (2018, "Norway", "Cross-Country Skiing", 5, 3, 2),
    (2018, "Norway", "Biathlon", 3, 2, 2),
    (2018, "Norway", "Alpine Skiing", 1, 1, 0),
    (2018, "Germany", "Biathlon", 2, 1, 1),
    (2018, "Germany", "Nordic Combined", 3, 1, 0),
    (2018, "Germany", "Luge", 2, 2, 1),
    (2018, "Canada", "Freestyle Skiing", 2, 2, 1),
    (2018, "Canada", "Short Track", 1, 0, 1),
    (2018, "Canada", "Figure Skating", 1, 1, 0),
    (2018, "USA", "Snowboarding", 1, 2, 1),
    (2018, "USA", "Alpine Skiing", 1, 1, 1),
    (2018, "USA", "Cross-Country Skiing", 1, 0, 1),
    (2018, "Russia", "Figure Skating", 2, 1, 0),
    (2018, "Russia", "Ice Hockey", 1, 0, 0),
    
    # 2022 Beijing
    (2022, "Norway", "Cross-Country Skiing", 6, 3, 3),
    (2022, "Norway", "Biathlon", 4, 2, 2),
    (2022, "Norway", "Alpine Skiing", 1, 1, 1),
    (2022, "Germany", "Biathlon", 2, 2, 1),
    (2022, "Germany", "Luge", 3, 1, 2),
    (2022, "Germany", "Nordic Combined", 1, 1, 0),
    (2022, "USA", "Snowboarding", 2, 2, 2),
    (2022, "USA", "Freestyle Skiing", 2, 1, 1),
    (2022, "USA", "Figure Skating", 1, 1, 0),
    (2022, "Canada", "Freestyle Skiing", 2, 1, 2),
    (2022, "Canada", "Short Track", 1, 0, 1),
    (2022, "China", "Short Track", 2, 1, 1),
    (2022, "China", "Freestyle Skiing", 2, 0, 0),
    (2022, "Russia", "Figure Skating", 2, 1, 1),
]


def load_historical_data():
    """
    Load historical Winter Olympics medal data.
    
    Returns:
        pd.DataFrame: DataFrame with columns [Year, Country, Category, Gold, Silver, Bronze, Points]
                     Points are calculated as Gold*3 + Silver*2 + Bronze*1
    """
    df = pd.DataFrame(
        HISTORICAL_DATA,
        columns=["Year", "Country", "Category", "Gold", "Silver", "Bronze"]
    )
    
    # Calculate fantasy points (3 for gold, 2 for silver, 1 for bronze)
    df["Points"] = df["Gold"] * 3 + df["Silver"] * 2 + df["Bronze"] * 1
    
    return df


def get_country_costs():
    """
    Get country costs for budget constraint.
    Based on historical performance, stronger countries cost more.
    
    Returns:
        dict: Country name -> cost mapping (total budget is 100)
    """
    # Historical performance-based costs
    costs = {
        "Norway": 18,
        "Germany": 15,
        "USA": 14,
        "Canada": 13,
        "Russia": 12,
        "China": 10,
        "Netherlands": 9,
        "Sweden": 9,
        "Switzerland": 8,
        "Austria": 8,
        "France": 7,
        "Italy": 7,
        "Japan": 7,
        "South Korea": 6,
        "Finland": 6,
        "Czech Republic": 5,
        "Great Britain": 5,
        "Poland": 4,
        "Slovenia": 4,
        "Australia": 3,
    }
    return costs


def get_all_categories():
    """
    Get all Winter Olympics sport categories.
    
    Returns:
        list: List of sport categories
    """
    return [
        "Alpine Skiing",
        "Biathlon",
        "Bobsled",
        "Cross-Country Skiing",
        "Curling",
        "Figure Skating",
        "Freestyle Skiing",
        "Ice Hockey",
        "Luge",
        "Nordic Combined",
        "Short Track",
        "Skeleton",
        "Ski Jumping",
        "Snowboarding",
        "Speed Skating",
    ]


def generate_synthetic_data(base_df, target_year=2026):
    """
    Generate synthetic data for future Olympics based on historical trends.
    Used for demonstration and testing.
    
    Args:
        base_df: Historical data DataFrame
        target_year: Year to generate predictions for
        
    Returns:
        pd.DataFrame: Synthetic data for target year
    """
    np.random.seed(42)
    
    countries = base_df["Country"].unique()
    categories = get_all_categories()
    
    synthetic_data = []
    
    for country in countries:
        # Get country's historical performance
        country_data = base_df[base_df["Country"] == country]
        avg_points = country_data.groupby("Category")["Points"].mean()
        
        for category in categories:
            # Use historical average or small random baseline
            if category in avg_points.index:
                base_points = avg_points[category]
            else:
                base_points = np.random.uniform(0, 2)
            
            # Add some noise
            noise = np.random.normal(0, 0.5)
            predicted_points = max(0, base_points + noise)
            
            # Convert back to medals (approximate distribution)
            gold = int(predicted_points / 3)
            remaining = predicted_points - gold * 3
            silver = int(remaining / 2)
            bronze = int(remaining - silver * 2)
            
            synthetic_data.append({
                "Year": target_year,
                "Country": country,
                "Category": category,
                "Gold": gold,
                "Silver": silver,
                "Bronze": bronze,
                "Points": predicted_points
            })
    
    return pd.DataFrame(synthetic_data)
