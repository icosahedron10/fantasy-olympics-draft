"""
Placement-based data module for Winter Olympics predictions.

Instead of predicting points directly, this module works with placement
distributions which better capture the inherent randomness in Olympic results.
Monte Carlo simulation then converts placement samples to points.
"""

import pandas as pd
import numpy as np
from pathlib import Path


# Sport to category mapping
SPORT_TO_CATEGORY = {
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

# Points for placements
PLACEMENT_POINTS = {1: 3, 2: 2, 3: 1}


def parse_placement(value):
    """
    Extract numeric placement from medal_or_placement column.

    Handles formats:
    - Medal: "1|Gold", "=2|Silver"
    - Tied: "=12"
    - Heat results: "25 r1/2", "=39 r1/2"
    - Pure numeric: "4", "5"
    - Special codes (returns None): "DNF", "DQ", "DNS", "AC"
    """
    if pd.isna(value):
        return None

    s = str(value).strip()

    # Medal formats: '1|Gold', '=2|Silver'
    if '|' in s:
        return int(s.split('|')[0].replace('=', ''))

    # Heat results (possibly with ties): '25 r1/2', '=39 r1/2'
    if ' ' in s:
        first_part = s.split()[0]
        if first_part.startswith('='):
            first_part = first_part[1:]
        if first_part.isdigit():
            return int(first_part)
        return None

    # Tied placements: '=12' -> 12
    if s.startswith('='):
        try:
            return int(s[1:])
        except ValueError:
            return None

    # Pure numeric: '4' -> 4
    if s.isdigit():
        return int(s)

    # Special codes: DNF, DQ, DNS, AC
    return None


def load_placement_data(source_path=None):
    """
    Load and parse placement data from Olympedia dataset.

    Args:
        source_path: Path to parquet file (default: canonical dataset)

    Returns:
        pd.DataFrame: Event-level data with parsed placements
    """
    if source_path is None:
        source_path = "data_final/olympedia_winter_1994_2022_event_noc_placements.parquet"

    df = pd.read_parquet(source_path)

    # Parse placements
    df["placement"] = df["medal_or_placement"].apply(parse_placement)

    # Add category
    df["category"] = df["sport"].map(SPORT_TO_CATEGORY)

    # Add points (for validation)
    df["points"] = df["placement"].map(lambda x: PLACEMENT_POINTS.get(x, 0) if pd.notna(x) else 0)

    return df


def build_placement_panel(df=None, source_path=None):
    """
    Build aggregated placement statistics panel.

    Aggregates per (year, noc, category):
    - placement_mean: Average placement across all entries
    - placement_std: Standard deviation of placements
    - placement_min: Best (lowest) placement
    - entry_count: Number of scoring entries (athletes/teams with placements)
    - unique_events: Number of unique events participated in
    - medal_count: Number of medals (placements 1-3)
    - points: Total fantasy points (for comparison)

    Note: entry_count is used for Monte Carlo simulation since each entry
    represents a separate scoring opportunity (e.g., relay teams, multiple
    athletes per event).

    Args:
        df: Pre-loaded placement data (optional)
        source_path: Path to source parquet (if df not provided)

    Returns:
        pd.DataFrame: Panel with placement statistics
    """
    if df is None:
        df = load_placement_data(source_path)

    # Filter to valid placements only
    valid = df[df["placement"].notna()].copy()

    # Aggregate by year, noc, category
    panel = valid.groupby(["year", "noc", "category"]).agg(
        placement_mean=("placement", "mean"),
        placement_std=("placement", "std"),
        placement_min=("placement", "min"),
        entry_count=("placement", "count"),  # Total entries with placements
        unique_events=("event", "nunique"),
        medal_count=("placement", lambda x: (x <= 3).sum()),
        points=("points", "sum"),
    ).reset_index()

    # Fill NaN std with 0 (single entry)
    panel["placement_std"] = panel["placement_std"].fillna(0)

    return panel


def build_full_placement_panel(df=None, source_path=None):
    """
    Build full panel with all (year, noc, category) combinations.

    Fills missing combinations with zeros/NaNs as appropriate.

    Args:
        df: Pre-loaded placement data (optional)
        source_path: Path to source parquet (if df not provided)

    Returns:
        pd.DataFrame: Full panel with all combinations
    """
    if df is None:
        df = load_placement_data(source_path)

    # Get base panel
    panel = build_placement_panel(df)

    # Create full index
    years = sorted(panel["year"].unique())
    nocs = sorted(panel["noc"].unique())
    categories = sorted(panel["category"].dropna().unique())

    full_index = pd.MultiIndex.from_product(
        [years, nocs, categories],
        names=["year", "noc", "category"]
    )
    full_panel = pd.DataFrame(index=full_index).reset_index()

    # Merge with actual data
    panel = full_panel.merge(
        panel,
        on=["year", "noc", "category"],
        how="left"
    )

    # Fill missing values
    panel["entry_count"] = panel["entry_count"].fillna(0).astype(int)
    panel["unique_events"] = panel["unique_events"].fillna(0).astype(int)
    panel["medal_count"] = panel["medal_count"].fillna(0).astype(int)
    panel["points"] = panel["points"].fillna(0).astype(int)
    # Leave placement stats as NaN for non-participants (important for modeling)

    return panel


def placement_to_points_monte_carlo(
    placement_mean,
    placement_std,
    entry_count,
    n_samples=1000,
    field_size=50,
    random_state=None
):
    """
    Convert placement distribution to points via Monte Carlo simulation.

    For each entry, samples a placement from Normal(mean, std), clipped to [1, field_size].
    Converts sampled placements to points (1st=3, 2nd=2, 3rd=1, else=0).

    Args:
        placement_mean: Mean placement (or array of means)
        placement_std: Std of placement (or array of stds)
        entry_count: Number of entries to simulate (athletes/teams with placements)
        n_samples: Number of Monte Carlo samples
        field_size: Maximum placement (clips samples)
        random_state: Random seed

    Returns:
        np.ndarray: Shape (n_samples,) with total points per simulation
    """
    rng = np.random.default_rng(random_state)

    # Handle scalar inputs
    placement_mean = np.atleast_1d(placement_mean)
    placement_std = np.atleast_1d(placement_std)
    entry_count = np.atleast_1d(entry_count).astype(int)

    total_points = np.zeros(n_samples)

    for mean, std, n_entries in zip(placement_mean, placement_std, entry_count):
        if n_entries == 0 or np.isnan(mean):
            continue

        # Use minimum std of 1.0 to ensure some variability
        std = max(std, 1.0)

        # Sample placements for all entries across all simulations
        # Shape: (n_samples, n_entries)
        sampled = rng.normal(mean, std, size=(n_samples, n_entries))

        # Clip to valid range and round to integers
        sampled = np.clip(np.round(sampled), 1, field_size).astype(int)

        # Convert to points
        points = np.where(sampled == 1, 3,
                  np.where(sampled == 2, 2,
                  np.where(sampled == 3, 1, 0)))

        # Sum across entries for each simulation
        total_points += points.sum(axis=1)

    return total_points


def simulate_country_points(country_predictions, n_samples=1000, random_state=None):
    """
    Simulate total points for a country using Monte Carlo.

    Args:
        country_predictions: DataFrame with columns:
            - placement_mean, placement_std, entry_count for each category
        n_samples: Number of simulations
        random_state: Random seed

    Returns:
        dict: Statistics of simulated points
    """
    rng = np.random.default_rng(random_state)

    total_points = placement_to_points_monte_carlo(
        country_predictions["placement_mean"].values,
        country_predictions["placement_std"].values,
        country_predictions["entry_count"].values,
        n_samples=n_samples,
        random_state=rng
    )

    return {
        "mean_points": total_points.mean(),
        "std_points": total_points.std(),
        "p20_points": np.percentile(total_points, 20),
        "p50_points": np.percentile(total_points, 50),
        "p80_points": np.percentile(total_points, 80),
        "min_points": total_points.min(),
        "max_points": total_points.max(),
    }


def get_country_costs(panel=None):
    """
    Calculate country costs based on historical performance.

    Cost is proportional to historical points performance.

    Args:
        panel: Placement panel (optional, loads default if not provided)

    Returns:
        dict: Country -> cost mapping
    """
    if panel is None:
        panel = build_placement_panel()

    # Average points per Olympics
    country_avg = panel.groupby("noc")["points"].mean().sort_values(ascending=False)

    # Scale to reasonable cost range (top country ~$18, minimum ~$1)
    max_avg = country_avg.max()
    costs = {}

    for noc, avg in country_avg.items():
        # Scale: top performer = $18, minimum = $1
        cost = max(1, round(18 * avg / max_avg, 1))
        costs[noc] = cost

    return costs


if __name__ == "__main__":
    # Quick test
    print("Loading placement data...")
    df = load_placement_data()
    print(f"Loaded {len(df)} records")
    print(f"Valid placements: {df['placement'].notna().sum()}")

    print("\nBuilding placement panel...")
    panel = build_placement_panel(df)
    print(f"Panel shape: {panel.shape}")
    print(panel.head(10))

    print("\nMonte Carlo test for NOR Nordic 2022...")
    nor_nordic = panel[(panel["noc"] == "NOR") & (panel["category"] == "Nordic") & (panel["year"] == 2022)]
    if len(nor_nordic) > 0:
        row = nor_nordic.iloc[0]
        result = simulate_country_points(nor_nordic, n_samples=10000)
        print(f"Actual points: {row['points']}")
        print(f"Simulated: {result}")
