#!/usr/bin/env python
"""
Parse edition index pages to extract event inventory.

For each cached edition index HTML, parses the DOM to extract all event links
and saves the inventory to data_raw/olympedia/index/edition_{edition_id}_events.json.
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

RESULT_URL_PATTERN = re.compile(r"/results/(\d+)")


def load_config():
    """Load configuration from config.yml."""
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def parse_edition_index(html_path: Path, edition_id: int, year: int, base_url: str) -> list[dict]:
    """
    Parse an edition index HTML file to extract event inventory.

    Returns a list of event records, each containing:
    - edition_id
    - year
    - sport_label
    - event_label
    - result_id
    - result_url
    """
    with open(html_path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")

    # Verify page title contains "Results by event" (case-insensitive)
    title = soup.find("title")
    if title and "results by event" not in title.get_text().lower():
        print(f"  WARNING: Page title does not contain 'Results by event': {title.get_text()}")

    events = []
    seen_result_ids = set()

    # Find sport sections - they are typically h2 or h3 headers followed by event links
    # The structure varies, so we look for links matching /results/\d+ and find their sport context

    # Strategy: Find all result links, then walk up to find the sport header
    result_links = soup.find_all("a", href=RESULT_URL_PATTERN)

    for link in result_links:
        href = link.get("href", "")
        match = RESULT_URL_PATTERN.search(href)
        if not match:
            continue

        result_id = match.group(1)
        event_label = link.get_text(strip=True)

        # Skip empty event labels
        if not event_label:
            continue

        # Find sport label by walking up the DOM to find the nearest header
        sport_label = find_sport_label(link)

        # Check for duplicate result_id within this edition
        if result_id in seen_result_ids:
            print(f"  WARNING: Duplicate result_id {result_id} for event '{event_label}'")
            continue
        seen_result_ids.add(result_id)

        # Construct absolute URL
        result_url = f"{base_url}/results/{result_id}"

        events.append({
            "edition_id": edition_id,
            "year": year,
            "sport_label": sport_label,
            "event_label": event_label,
            "result_id": result_id,
            "result_url": result_url,
        })

    return events


def find_sport_label(link_element) -> str:
    """
    Find the sport label for an event link by walking up the DOM.

    Looks for the nearest preceding header (h2, h3, h4) or table header.
    """
    # Walk up through parents looking for a header sibling
    current = link_element

    for _ in range(20):  # Limit search depth
        parent = current.parent
        if parent is None:
            break

        # Look for preceding siblings that are headers
        for sibling in parent.find_all_previous(["h2", "h3", "h4"]):
            text = sibling.get_text(strip=True)
            if text:
                return text

        # Also check if parent has a header child before the link
        for child in parent.children:
            if child == current:
                break
            if hasattr(child, "name") and child.name in ["h2", "h3", "h4"]:
                text = child.get_text(strip=True)
                if text:
                    return text

        current = parent

    return "Unknown Sport"


def validate_events(events: list[dict], edition_id: int) -> bool:
    """
    Validate event inventory.

    Returns True if valid, False otherwise.
    """
    valid = True

    # Check all result URLs match pattern
    for event in events:
        if not RESULT_URL_PATTERN.search(event["result_url"]):
            print(f"  ERROR: Invalid result URL: {event['result_url']}")
            valid = False

    # Check no duplicate result_ids
    result_ids = [e["result_id"] for e in events]
    if len(result_ids) != len(set(result_ids)):
        print(f"  ERROR: Duplicate result_ids found in edition {edition_id}")
        valid = False

    return valid


def main():
    """Parse all edition index pages."""
    config = load_config()
    base_url = config["base_url"]
    edition_ids = config["edition_ids"]
    edition_year_map = config["edition_year_map"]

    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Parsing {len(edition_ids)} edition index pages...")
    print()

    total_events = 0
    failed = []

    for edition_id in edition_ids:
        year = edition_year_map.get(edition_id, 0)
        html_path = HTML_DIR / f"editions_{edition_id}_result.html"
        output_path = INDEX_DIR / f"edition_{edition_id}_events.json"

        print(f"Parsing edition {edition_id} ({year}): {html_path.name}")

        if not html_path.exists():
            print(f"  ERROR: HTML file not found: {html_path}")
            failed.append((edition_id, year, "HTML file not found"))
            print()
            continue

        try:
            events = parse_edition_index(html_path, edition_id, year, base_url)

            if not validate_events(events, edition_id):
                failed.append((edition_id, year, "Validation failed"))
                print()
                continue

            # Save to JSON
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(events, f, indent=2)

            print(f"  Found {len(events)} events")
            print(f"  Saved: {output_path.relative_to(REPO_ROOT)}")

            # Show sport breakdown
            sports = {}
            for event in events:
                sport = event["sport_label"]
                sports[sport] = sports.get(sport, 0) + 1
            print(f"  Sports: {len(sports)} distinct")

            total_events += len(events)
            print()

        except Exception as e:
            print(f"  ERROR: {e}")
            failed.append((edition_id, year, str(e)))
            print()

    # Summary
    print("=" * 60)
    succeeded = len(edition_ids) - len(failed)
    print(f"Completed: {succeeded}/{len(edition_ids)} editions parsed")
    print(f"Total events found: {total_events}")

    if failed:
        print()
        print("FAILED editions:")
        for edition_id, year, error in failed:
            print(f"  - {edition_id} ({year}): {error}")
        print()
        print("BUILD FAILED: Not all index pages could be parsed.")
        sys.exit(1)
    else:
        print("All index pages parsed successfully.")
        sys.exit(0)


if __name__ == "__main__":
    main()
