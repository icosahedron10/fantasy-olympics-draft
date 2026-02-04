#!/usr/bin/env python
"""
Parse event result pages to extract placement data.

For each results_{result_id}.html file, parses the DOM to extract:
- metadata: year (from inventory), sport (from breadcrumb), event (from h1)
- results table: first table with headers containing "Pos", "NOC", and ("Competitor" OR "Team")
- placements: NOC extracted from anchor tag, placement preserved verbatim, medal detected

Saves to data_intermediate/event_{result_id}.json with records:
  year, noc, sport, event, medal_or_placement, edition_id, result_id, source_url
"""

import json
import re
import sys
from pathlib import Path

import yaml
from bs4 import BeautifulSoup

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "config.yml"
HTML_DIR = REPO_ROOT / "data_raw" / "olympedia" / "html"
INDEX_DIR = REPO_ROOT / "data_raw" / "olympedia" / "index"
INTERMEDIATE_DIR = REPO_ROOT / "data_intermediate"

# Regex to match NOC: exactly 3 uppercase letters
NOC_PATTERN = re.compile(r"^[A-Z]{3}$")


def load_config():
    """Load configuration from config.yml."""
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def load_event_inventory():
    """
    Load all events from edition JSON files.

    Returns a dict mapping result_id -> event metadata.
    """
    inventory = {}
    edition_files = sorted(INDEX_DIR.glob("edition_*.json"))

    for event_file in edition_files:
        with open(event_file, "r", encoding="utf-8") as f:
            edition_events = json.load(f)
            for event in edition_events:
                result_id = event["result_id"]
                inventory[result_id] = event

    return inventory


def extract_sport_from_breadcrumb(soup):
    """
    Extract sport label from breadcrumb navigation.

    Breadcrumb structure: Home > Games > Year > Sport > Event
    The sport is the 4th link (index 3) in the breadcrumb.
    Returns the Sport part, or "Unknown Sport" if not found.
    """
    breadcrumb = soup.find("ol", class_="breadcrumb")
    if not breadcrumb:
        return "Unknown Sport"

    # Find all links in breadcrumb
    links = breadcrumb.find_all("a")

    # Breadcrumb: Home(0) > Games(1) > Year(2) > Sport(3) > Event(active, no link)
    if len(links) >= 4:
        return links[3].get_text(strip=True)

    return "Unknown Sport"


def extract_event_from_h1(soup):
    """
    Extract event label from h1 tag.

    Returns the text from h1, or "Unknown Event" if not found.
    """
    h1 = soup.find("h1")
    if h1:
        return h1.get_text(strip=True)

    return "Unknown Event"


def find_results_table(soup):
    """
    Find the results table: first table with headers containing "Pos", "NOC",
    and either "Competitor" or "Team".

    Returns the table element, or None if not found.
    """
    tables = soup.find_all("table")

    for table in tables:
        headers = table.find_all("th")
        header_texts = [h.get_text(strip=True) for h in headers]

        # Check for required columns
        has_pos = any("Pos" in text for text in header_texts)
        has_noc = any("NOC" in text for text in header_texts)
        has_competitor_or_team_or_pair = any(
            "Competitor" in text or "Team" in text or "Pair" in text
            for text in header_texts
        )

        if has_pos and has_noc and has_competitor_or_team_or_pair:
            return table

    return None


def get_column_index(table, column_name):
    """
    Get the index of a column in a table by header name.

    column_name: string to search for in header text (partial match)
    Returns the column index, or -1 if not found.
    """
    headers = table.find_all("th")
    for i, header in enumerate(headers):
        if column_name in header.get_text(strip=True):
            return i

    return -1


def extract_noc_from_cell(cell):
    """
    Extract NOC from a cell by finding an anchor tag with [A-Z]{3} text.

    Returns NOC string if valid anchor found, None otherwise.
    """
    anchor = cell.find("a")
    if not anchor:
        return None

    anchor_text = anchor.get_text(strip=True)

    if NOC_PATTERN.match(anchor_text):
        return anchor_text

    return None


def detect_medal_in_row(row):
    """
    Detect if row contains a medal (Gold, Silver, or Bronze).

    Scans all cells in the row for the medal text.
    Returns "Gold", "Silver", "Bronze", or None.
    """
    cells = row.find_all("td")

    for cell in cells:
        text = cell.get_text(strip=True)
        if text in ["Gold", "Silver", "Bronze"]:
            return text

    return None


def parse_results_table(table, year, sport, event, edition_id, result_id, source_url):
    """
    Parse the results table to extract placement records.

    Returns a list of record dicts:
      year, noc, sport, event, medal_or_placement, edition_id, result_id, source_url
    """
    records = []

    # Find column indices
    pos_col = get_column_index(table, "Pos")
    noc_col = get_column_index(table, "NOC")

    if pos_col == -1 or noc_col == -1:
        return records  # Columns not found

    # Process rows (skip header)
    rows = table.find_all("tr")[1:]

    for row in rows:
        cells = row.find_all("td")

        # Skip if not enough cells
        if len(cells) <= max(pos_col, noc_col):
            continue

        # Extract placement (verbatim from "Pos" column)
        placement = cells[pos_col].get_text(strip=True)

        # Extract NOC from anchor tag
        noc = extract_noc_from_cell(cells[noc_col])

        # Skip rows without valid NOC anchor
        if not noc:
            continue

        # Detect medal
        medal = detect_medal_in_row(row)

        # Format medal_or_placement
        if medal:
            medal_or_placement = f"{placement}|{medal}"
        else:
            medal_or_placement = placement

        # Create record
        record = {
            "year": year,
            "noc": noc,
            "sport": sport,
            "event": event,
            "medal_or_placement": medal_or_placement,
            "edition_id": edition_id,
            "result_id": result_id,
            "source_url": source_url,
        }

        records.append(record)

    return records


def parse_result_file(html_path, inventory):
    """
    Parse a result HTML file to extract placement records.

    Returns a tuple: (records, error_message)
    - records: list of record dicts, or [] if error
    - error_message: string describing any error, or None if success
    """
    result_id = html_path.stem.replace("results_", "")

    # Look up event metadata
    if result_id not in inventory:
        return (
            [],
            f"result_id {result_id} not found in inventory",
        )

    event_meta = inventory[result_id]
    year = event_meta["year"]
    edition_id = event_meta["edition_id"]
    source_url = event_meta["result_url"]

    # Parse HTML
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            soup = BeautifulSoup(f, "html.parser")
    except Exception as e:
        return [], f"Failed to parse HTML: {e}"

    # Extract metadata
    sport = extract_sport_from_breadcrumb(soup)
    event = extract_event_from_h1(soup)

    # Find results table
    table = find_results_table(soup)
    if not table:
        return [], "Results table not found (no table with Pos, NOC, Competitor/Team)"

    # Parse table
    records = parse_results_table(table, year, sport, event, edition_id, result_id, source_url)

    if not records:
        return [], "No valid records extracted from results table"

    return records, None


def main():
    """Parse all event result pages."""
    config = load_config()
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)

    # Load event inventory
    inventory = load_event_inventory()

    # Find all result HTML files
    html_files = sorted(HTML_DIR.glob("results_*.html"))

    print(f"Parsing {len(html_files)} event result pages...")
    print()

    failed = []
    total_records = 0

    for file_index, html_path in enumerate(html_files, 1):
        result_id = html_path.stem.replace("results_", "")

        print(f"[{file_index}/{len(html_files)}] Parsing {result_id}...", end=" ")

        records, error = parse_result_file(html_path, inventory)

        if error:
            print(f"ERROR: {error}")
            failed.append((result_id, error))
            continue

        # Save records to JSON
        output_path = INTERMEDIATE_DIR / f"event_{result_id}.json"

        try:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2)

            print(f"Saved {len(records)} records to {output_path.name}")
            total_records += len(records)

        except Exception as e:
            print(f"ERROR saving file: {e}")
            failed.append((result_id, f"Failed to save output: {e}"))

    # Summary
    print()
    print("=" * 80)
    succeeded = len(html_files) - len(failed)
    print(f"Completed: {succeeded}/{len(html_files)} event result pages parsed")
    print(f"Total records extracted: {total_records}")

    if failed:
        print()
        print("FAILED events:")
        for result_id, error in failed:
            print(f"  - {result_id}: {error}")
        print()
        print("BUILD FAILED: Not all event pages could be parsed.")
        sys.exit(1)
    else:
        print("All event result pages parsed successfully.")
        sys.exit(0)


if __name__ == "__main__":
    main()
