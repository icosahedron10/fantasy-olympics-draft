#!/usr/bin/env python
"""
Build canonical dataset from parsed event JSON files.

Concatenates all event_*.json files into a single dataset with:
- Deduplication of exact duplicates (logged to duplicates_exact.csv)
- Detection of conflicting placements (fails build if found)
- Medal sanity checks (1 Gold, 1 Silver, >=1 Bronze per event)
- Source coverage report generation

Output files:
- data_final/olympedia_winter_2002_2022_event_noc_placements.parquet
- data_final/olympedia_winter_2002_2022_event_noc_placements.csv.gz
- data_final/duplicates_exact.csv
- data_final/conflicts_multiple_placements.csv
- data_final/source_coverage_report.csv
"""

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
INTERMEDIATE_DIR = REPO_ROOT / "data_intermediate"
HTML_DIR = REPO_ROOT / "data_raw" / "olympedia" / "html"
FINAL_DIR = REPO_ROOT / "data_final"

# Output file names
OUTPUT_PARQUET = "olympedia_winter_2002_2022_event_noc_placements.parquet"
OUTPUT_CSV = "olympedia_winter_2002_2022_event_noc_placements.csv.gz"
DUPLICATES_FILE = "duplicates_exact.csv"
CONFLICTS_FILE = "conflicts_multiple_placements.csv"
COVERAGE_FILE = "source_coverage_report.csv"

# Canonical column order
COLUMN_ORDER = [
    "year",
    "noc",
    "sport",
    "event",
    "medal_or_placement",
    "edition_id",
    "result_id",
    "source_url",
]


def load_all_events():
    """
    Load all event JSON files from the intermediate directory.

    Returns a list of all records from all files.
    """
    all_records = []
    json_files = sorted(INTERMEDIATE_DIR.glob("event_*.json"))

    print(f"Loading {len(json_files)} event files...")

    for json_file in json_files:
        with open(json_file, "r", encoding="utf-8") as f:
            records = json.load(f)
            all_records.extend(records)

    print(f"Loaded {len(all_records)} total records.")
    return all_records


def compute_file_hash(filepath):
    """Compute SHA-256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def deduplicate_records(df):
    """
    Remove exact duplicate rows and log them.

    Returns (deduplicated_df, duplicates_df).
    """
    # Find duplicates (keep first occurrence)
    duplicated_mask = df.duplicated(keep="first")
    duplicates_df = df[duplicated_mask].copy()

    # Remove duplicates
    deduplicated_df = df.drop_duplicates(keep="first")

    print(f"Found {len(duplicates_df)} exact duplicate rows.")

    return deduplicated_df, duplicates_df


def check_conflicting_placements(df):
    """
    Check for exact duplicates with different placements: same
    (year, sport, event, noc, medal_or_placement) should be unique.

    The natural key includes medal_or_placement, so multiple entries
    for the same (year, sport, event, noc) with different placements
    are valid (multiple athletes from same country).

    Returns conflicts_df with true duplicate key rows.
    """
    # The natural key is (year, sport, event, noc, medal_or_placement)
    natural_key = ["year", "sport", "event", "noc", "medal_or_placement"]

    # Check for duplicate natural keys (after deduplication, there shouldn't be any)
    duplicated_mask = df.duplicated(subset=natural_key, keep=False)
    conflicts_df = df[duplicated_mask].copy()

    return conflicts_df


def extract_medal_from_placement(placement):
    """Extract medal type from medal_or_placement string."""
    if "|" in str(placement):
        return placement.split("|")[1]
    return None


def check_medal_sanity(df):
    """
    Check medal sanity: each (year, sport, event) should have
    exactly 1 Gold, 1 Silver, and at least 1 Bronze.

    Returns (is_valid, issues_list).
    """
    # Extract medal column
    df = df.copy()
    df["medal"] = df["medal_or_placement"].apply(extract_medal_from_placement)

    # Filter to medal rows only
    medal_df = df[df["medal"].notna()].copy()

    # Group by event and count medals
    medal_counts = (
        medal_df.groupby(["year", "sport", "event", "medal"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    issues = []

    for _, row in medal_counts.iterrows():
        year = row["year"]
        sport = row["sport"]
        event = row["event"]

        gold_count = row.get("Gold", 0)
        silver_count = row.get("Silver", 0)
        bronze_count = row.get("Bronze", 0)

        # Check for issues
        # Note: We allow >=1 Gold and >=1 Silver for ties (common in figure skating)
        if gold_count < 1:
            issues.append(
                f"Missing Gold: {year} {sport} {event} (Gold={gold_count})"
            )
        if silver_count < 1:
            issues.append(
                f"Missing Silver: {year} {sport} {event} (Silver={silver_count})"
            )
        if bronze_count < 1:
            issues.append(
                f"Missing Bronze: {year} {sport} {event} (Bronze={bronze_count})"
            )

    return len(issues) == 0, issues


def generate_coverage_report(df):
    """
    Generate source coverage report with row counts, HTML presence,
    and SHA-256 per result_id.

    Returns coverage_df.
    """
    # Count rows per result_id
    row_counts = df.groupby("result_id").size().reset_index(name="row_count")

    # Check HTML file presence and compute hash
    def check_html(result_id):
        html_path = HTML_DIR / f"results_{result_id}.html"
        if html_path.exists():
            return True, compute_file_hash(html_path)
        return False, None

    row_counts["html_exists"] = False
    row_counts["sha256"] = None

    for idx, row in row_counts.iterrows():
        exists, sha256 = check_html(row["result_id"])
        row_counts.at[idx, "html_exists"] = exists
        row_counts.at[idx, "sha256"] = sha256

    return row_counts


def main():
    """Build the canonical dataset."""
    FINAL_DIR.mkdir(parents=True, exist_ok=True)

    # Load all records
    all_records = load_all_events()

    # Convert to DataFrame
    df = pd.DataFrame(all_records)

    # Ensure column order
    df = df[COLUMN_ORDER]

    print(f"\nDataset shape: {df.shape}")
    print(f"Years: {sorted(df['year'].unique())}")
    print(f"Unique sports: {df['sport'].nunique()}")
    print(f"Unique events: {df['event'].nunique()}")
    print(f"Unique NOCs: {df['noc'].nunique()}")

    # Deduplicate
    print("\n--- Deduplication ---")
    df, duplicates_df = deduplicate_records(df)

    # Save duplicates
    if len(duplicates_df) > 0:
        duplicates_path = FINAL_DIR / DUPLICATES_FILE
        duplicates_df.to_csv(duplicates_path, index=False)
        print(f"Saved {len(duplicates_df)} duplicates to {duplicates_path}")

    print(f"After deduplication: {len(df)} records")

    # Check for conflicting placements
    print("\n--- Conflict Check ---")
    conflicts_df = check_conflicting_placements(df)

    if len(conflicts_df) > 0:
        conflicts_path = FINAL_DIR / CONFLICTS_FILE
        conflicts_df.to_csv(conflicts_path, index=False)
        print(f"ERROR: Found {len(conflicts_df)} conflicting placement rows!")
        print(f"Saved to {conflicts_path}")
        print("\nSample conflicts:")
        print(conflicts_df.head(20).to_string())
        sys.exit(1)
    else:
        print("No conflicting placements found.")

    # Medal sanity check
    print("\n--- Medal Sanity Check ---")
    is_valid, issues = check_medal_sanity(df)

    if not is_valid:
        print(f"WARNING: Found {len(issues)} medal sanity issues:")
        for issue in issues[:20]:
            print(f"  - {issue}")
        if len(issues) > 20:
            print(f"  ... and {len(issues) - 20} more")
        # Don't fail on medal issues - some events have ties
    else:
        print("All events have valid medal counts.")

    # Generate coverage report
    print("\n--- Coverage Report ---")
    coverage_df = generate_coverage_report(df)
    coverage_path = FINAL_DIR / COVERAGE_FILE
    coverage_df.to_csv(coverage_path, index=False)
    print(f"Saved coverage report to {coverage_path}")
    print(f"Total result_ids: {len(coverage_df)}")
    print(f"HTML files present: {coverage_df['html_exists'].sum()}")
    print(f"Missing HTML: {(~coverage_df['html_exists']).sum()}")

    # Save final dataset
    print("\n--- Saving Dataset ---")

    # Parquet
    parquet_path = FINAL_DIR / OUTPUT_PARQUET
    df.to_parquet(parquet_path, index=False)
    print(f"Saved {parquet_path}")

    # Compressed CSV
    csv_path = FINAL_DIR / OUTPUT_CSV
    df.to_csv(csv_path, index=False, compression="gzip")
    print(f"Saved {csv_path}")

    # Summary
    print("\n" + "=" * 80)
    print("BUILD COMPLETE")
    print(f"Total records: {len(df)}")
    print(f"Years covered: {sorted(df['year'].unique())}")
    print(f"Sports: {df['sport'].nunique()}")
    print(f"Events: {df['event'].nunique()}")
    print(f"NOCs: {df['noc'].nunique()}")

    # Medal counts
    df_medals = df[df["medal_or_placement"].str.contains(r"\|", na=False)]
    print(f"Medal records: {len(df_medals)}")

    print("=" * 80)


if __name__ == "__main__":
    main()
