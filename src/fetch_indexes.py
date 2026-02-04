#!/usr/bin/env python
"""
Fetch edition index pages from Olympedia.

For each edition_id in config.yml, fetches the "Results by Event" page
and saves the raw HTML to data_raw/olympedia/html/editions_{edition_id}_result.html.
Tracks all fetches in manifest.csv with path, sha256, fetched_at_utc, source_url.
"""

import csv
import hashlib
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "config.yml"
HTML_DIR = REPO_ROOT / "data_raw" / "olympedia" / "html"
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
            print(f"  Attempt {attempt}/{MAX_RETRIES} failed: {e}")
            if attempt < MAX_RETRIES:
                backoff = RETRY_BACKOFF_SECONDS * attempt
                print(f"  Retrying in {backoff} seconds...")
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


def main():
    """Fetch all edition index pages."""
    config = load_config()
    base_url = config["base_url"]
    edition_ids = config["edition_ids"]
    edition_year_map = config["edition_year_map"]
    rate_limit = config["rate_limit_seconds"]
    user_agent = config["user_agent"]

    HTML_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Fetching {len(edition_ids)} edition index pages...")
    print(f"Rate limit: {rate_limit} seconds between requests")
    print()

    failed = []

    for edition_id in edition_ids:
        year = edition_year_map.get(edition_id, "unknown")
        url = f"{base_url}/editions/{edition_id}/result"
        output_path = HTML_DIR / f"editions_{edition_id}_result.html"
        relative_path = output_path.relative_to(REPO_ROOT)

        print(f"Fetching edition {edition_id} ({year}): {url}")

        try:
            content = fetch_with_retry(url, user_agent, rate_limit)
            sha256 = compute_sha256(content)
            fetched_at = datetime.now(timezone.utc).isoformat()

            output_path.write_bytes(content)
            append_to_manifest(str(relative_path), sha256, fetched_at, url)

            print(f"  Saved: {relative_path} ({len(content)} bytes)")
            print(f"  SHA-256: {sha256[:16]}...")
            print()

        except RuntimeError as e:
            print(f"  ERROR: {e}")
            failed.append((edition_id, year, str(e)))
            print()

    # Summary
    print("=" * 60)
    succeeded = len(edition_ids) - len(failed)
    print(f"Completed: {succeeded}/{len(edition_ids)} edition index pages fetched")

    if failed:
        print()
        print("FAILED editions:")
        for edition_id, year, error in failed:
            print(f"  - {edition_id} ({year}): {error}")
        print()
        print("BUILD FAILED: Not all index pages could be fetched.")
        sys.exit(1)
    else:
        print("All index pages fetched successfully.")
        sys.exit(0)


if __name__ == "__main__":
    main()
