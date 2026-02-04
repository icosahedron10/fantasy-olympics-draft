#!/usr/bin/env python
"""
Fetch event result pages from Olympedia.

For each event in the event inventory JSON files, fetches the result page
and saves the raw HTML to data_raw/olympedia/html/results_{result_id}.html.
Tracks all fetches in manifest.csv with path, sha256, fetched_at_utc, source_url.
"""

import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "config.yml"
HTML_DIR = REPO_ROOT / "data_raw" / "olympedia" / "html"
INDEX_DIR = REPO_ROOT / "data_raw" / "olympedia" / "index"
MANIFEST_PATH = REPO_ROOT / "data_raw" / "olympedia" / "manifest.csv"

MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2


def load_config():
    """Load configuration from config.yml."""
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def compute_sha256(content: bytes) -> str:
    """Compute SHA-256 hash of content."""
    return hashlib.sha256(content).hexdigest()


def fetch_with_retry(url: str, user_agent: str, rate_limit: float) -> bytes:
    """
    Fetch URL content with retry logic.

    Retries up to MAX_RETRIES times with exponential backoff.
    Raises RuntimeError if all retries fail.
    """
    headers = {"User-Agent": user_agent}

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            time.sleep(rate_limit)
            return response.content
        except requests.RequestException as e:
            print(f"    Attempt {attempt}/{MAX_RETRIES} failed: {e}")
            if attempt < MAX_RETRIES:
                backoff = RETRY_BACKOFF_SECONDS * attempt
                print(f"    Retrying in {backoff} seconds...")
                time.sleep(backoff)
            else:
                raise RuntimeError(f"Failed to fetch {url} after {MAX_RETRIES} attempts") from e


def append_to_manifest(path: str, sha256: str, fetched_at: str, source_url: str):
    """Append a row to manifest.csv, creating the file with headers if needed."""
    file_exists = MANIFEST_PATH.exists()

    with open(MANIFEST_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["path", "sha256", "fetched_at_utc", "source_url"])
        writer.writerow([path, sha256, fetched_at, source_url])


def load_all_events():
    """
    Load all events from edition JSON files.

    Returns a list of event dictionaries.
    """
    events = []
    edition_files = sorted(INDEX_DIR.glob("edition_*.json"))

    for event_file in edition_files:
        with open(event_file, "r", encoding="utf-8") as f:
            edition_events = json.load(f)
            events.extend(edition_events)

    return events


def main():
    """Fetch all event result pages."""
    config = load_config()
    rate_limit = config["rate_limit_seconds"]
    user_agent = config["user_agent"]

    HTML_DIR.mkdir(parents=True, exist_ok=True)

    # Load all events from inventory
    events = load_all_events()

    print(f"Fetching {len(events)} event result pages...")
    print(f"Rate limit: {rate_limit} seconds between requests")
    print()

    failed = []
    skipped = 0

    for event_index, event in enumerate(events, 1):
        edition_id = event["edition_id"]
        year = event["year"]
        sport_label = event["sport_label"]
        event_label = event["event_label"]
        result_id = event["result_id"]
        result_url = event["result_url"]

        output_path = HTML_DIR / f"results_{result_id}.html"
        relative_path = output_path.relative_to(REPO_ROOT)

        # Skip if file already exists (allow resuming)
        if output_path.exists():
            print(
                f"[{event_index}/{len(events)}] Skipping {result_id} ({year} {sport_label}): "
                f"file exists"
            )
            skipped += 1
            continue

        print(
            f"[{event_index}/{len(events)}] Fetching {result_id} ({year} {sport_label} - {event_label})"
        )

        try:
            content = fetch_with_retry(result_url, user_agent, rate_limit)
            sha256 = compute_sha256(content)
            fetched_at = datetime.now(timezone.utc).isoformat()

            output_path.write_bytes(content)
            append_to_manifest(str(relative_path), sha256, fetched_at, result_url)

            print(f"  Saved: {relative_path} ({len(content)} bytes)")

        except RuntimeError as e:
            print(f"  ERROR: {e}")
            failed.append((result_id, year, sport_label, event_label, str(e)))

    # Summary
    print()
    print("=" * 80)
    succeeded = len(events) - len(failed) - skipped
    print(
        f"Completed: {succeeded} new + {skipped} skipped = {succeeded + skipped}/{len(events)} "
        f"event result pages"
    )

    if failed:
        print()
        print("FAILED events:")
        for result_id, year, sport, event, error in failed:
            print(f"  - {result_id} ({year} {sport} - {event}): {error}")
        print()
        print("BUILD FAILED: Not all event pages could be fetched.")
        sys.exit(1)
    else:
        print("All event result pages fetched successfully.")
        sys.exit(0)


if __name__ == "__main__":
    main()
