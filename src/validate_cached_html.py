#!/usr/bin/env python
"""
Validate cached HTML files for quality and completeness.

Checks each results_*.html file for:
- Minimum file size (not empty or truncated)
- Valid HTML structure
- Presence of expected content (results table or error markers)
- HTTP error pages (429, 404, 500, etc.)

Corrupted or invalid files are moved to a quarantine directory for review.
"""

import sys
from pathlib import Path

from bs4 import BeautifulSoup

REPO_ROOT = Path(__file__).resolve().parent.parent
HTML_DIR = REPO_ROOT / "data_raw" / "olympedia" / "html"
QUARANTINE_DIR = REPO_ROOT / "data_raw" / "olympedia" / "quarantine"

MIN_FILE_SIZE_BYTES = 5000  # Realistic event pages are >10KB, be conservative
ERROR_MARKERS = [
    "429 Too Many Requests",
    "429 Error",
    "Rate limit exceeded",
    "404 Not Found",
    "500 Internal Server Error",
    "503 Service Unavailable",
    "Access Denied",
]


def validate_html_file(html_path: Path) -> tuple[bool, str]:
    """
    Validate a single HTML file.

    Returns: (is_valid, error_message)
    - is_valid: True if file passes all checks
    - error_message: Description of validation failure, or "" if valid
    """
    result_id = html_path.stem.replace("results_", "")

    # Check file size
    file_size = html_path.stat().st_size
    if file_size < MIN_FILE_SIZE_BYTES:
        return False, f"File too small: {file_size} bytes (minimum {MIN_FILE_SIZE_BYTES})"

    # Read and parse HTML
    try:
        with open(html_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
            soup = BeautifulSoup(content, "html.parser")
    except Exception as e:
        return False, f"Failed to parse HTML: {e}"

    # Check for HTTP error markers in content
    for marker in ERROR_MARKERS:
        if marker.lower() in content.lower():
            return False, f"Contains error marker: '{marker}'"

    # Check for expected page structure
    # Valid event pages should have:
    # 1. A title or h1
    # 2. At least one table (results table)

    h1 = soup.find("h1")
    if not h1:
        return False, "Missing h1 tag (not a valid event page)"

    tables = soup.find_all("table")
    if not tables:
        return False, "No tables found (expected results table)"

    # Check if any table has result-like headers
    has_results_table = False
    for table in tables:
        headers = table.find_all("th")
        header_texts = [h.get_text(strip=True) for h in headers]

        # Check for typical result table headers
        if any("Pos" in text for text in header_texts):
            has_results_table = True
            break

    if not has_results_table:
        return False, "No results table found (no table with 'Pos' header)"

    # All checks passed
    return True, ""


def main():
    """Validate all cached HTML files."""
    QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)

    html_files = sorted(HTML_DIR.glob("results_*.html"))

    print(f"Validating {len(html_files)} cached HTML files...")
    print(f"Minimum file size: {MIN_FILE_SIZE_BYTES} bytes")
    print()

    valid_count = 0
    invalid_count = 0
    invalid_files = []

    for file_index, html_path in enumerate(html_files, 1):
        result_id = html_path.stem.replace("results_", "")

        is_valid, error_msg = validate_html_file(html_path)

        if is_valid:
            valid_count += 1
            if file_index % 50 == 0:
                print(f"[{file_index}/{len(html_files)}] Validated {valid_count} files so far...")
        else:
            invalid_count += 1
            invalid_files.append((result_id, html_path, error_msg))
            print(f"[{file_index}/{len(html_files)}] ✗ INVALID: {result_id} - {error_msg}")

    # Summary
    print()
    print("=" * 80)
    print(f"Validation complete: {valid_count} valid, {invalid_count} invalid")
    print("=" * 80)

    if invalid_files:
        print()
        print(f"Moving {invalid_count} invalid files to quarantine...")
        print()

        for result_id, html_path, error_msg in invalid_files:
            quarantine_path = QUARANTINE_DIR / html_path.name
            html_path.rename(quarantine_path)
            print(f"  Moved: {html_path.name} -> quarantine/")
            print(f"    Reason: {error_msg}")

        print()
        print(f"Invalid files moved to: {QUARANTINE_DIR}")
        print("These files will be re-fetched on next fetch run.")
        print()
        print("To restore quarantined files (if needed):")
        print(f"  mv {QUARANTINE_DIR}/*.html {HTML_DIR}/")
    else:
        print()
        print("All cached files are valid! ✓")

    sys.exit(0)


if __name__ == "__main__":
    main()
