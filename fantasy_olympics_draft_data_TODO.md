# Olympedia Winter Olympics Canonical Dataset TODO

This document is an exact, step‑by‑step specification for extracting, parsing, validating, and freezing a **clean, event‑level Winter Olympics dataset** from Olympedia. It is written to be followed literally.

Target canonical row schema:

(year, NOC, sport, event, medal_or_placement)

---

## 1. Scope and Coverage

- Games: **Last 6 Winter Olympics**
  - 2002 Salt Lake City
  - 2006 Torino
  - 2010 Vancouver
  - 2014 Sochi
  - 2018 PyeongChang
  - 2022 Beijing
- Granularity: **Event‑level**
- Unit of record: **One country (NOC) per event placement**
- Placements: **All placements as published by Olympedia** (numeric, ties, DNF/DNS/DSQ)
- Medals: Gold, Silver, Bronze (preserved explicitly)

---

## 2. Authoritative Source Pages

### 2.1 Edition “Results by Event” Index Pages (Entry Points)

These pages enumerate every sport and every event for a given Games.

URL pattern:

https://www.olympedia.org/editions/{edition_id}/result

Edition IDs and years (hard‑coded mapping):

- 47 → 2002
- 49 → 2006
- 57 → 2010
- 58 → 2014
- 60 → 2018
- 62 → 2022

Verification page:

https://www.olympedia.org/editions/results

---

### 2.2 Event Result Pages (Primary Extraction Target)

Each individual event has a unique result page containing placements and medals.

URL pattern:

https://www.olympedia.org/results/{result_id}

Examples:

- Downhill, Men (Beijing 2022): /results/19019500
- Ice Hockey, Men (Beijing 2022): /results/19020200

---

## 3. Repository and File Layout

Create the following structure exactly:

```
data_raw/
  olympedia/
    html/
      editions_<edition_id>_result.html
      results_<result_id>.html
    index/
      edition_<edition_id>_events.json
    manifest.csv

data_intermediate/
  event_<result_id>.json

data_final/
  olympedia_winter_2002_2022_event_noc_placements.parquet
  olympedia_winter_2002_2022_event_noc_placements.csv.gz
  medal_counts_by_event.csv
  source_coverage_report.csv
  duplicates_exact.csv
  conflicts_multiple_placements.csv

src/
logs/
docs/
config.yml
Makefile
```

---

## 4. Configuration File (`config.yml`)

```
base_url: https://www.olympedia.org
edition_ids: [47, 49, 57, 58, 60, 62]
edition_year_map:
  47: 2002
  49: 2006
  57: 2010
  58: 2014
  60: 2018
  62: 2022
rate_limit_seconds: 1.0
user_agent: "<descriptive UA>"
```

---

## 5. Step‑by‑Step Pipeline

### 5.1 Fetch Edition Index Pages

For each `edition_id`:

1. GET https://www.olympedia.org/editions/{edition_id}/result
2. Save raw HTML to:
   data_raw/olympedia/html/editions_{edition_id}_result.html
3. Compute SHA‑256 hash
4. Append to `manifest.csv`:
   - path
   - sha256
   - fetched_at_utc
   - source_url
5. Enforce rate limit and retry logic (3 retries max)

Fail the run if any index page cannot be fetched.

---

### 5.2 Parse Edition Index Pages → Event Inventory

For each cached edition index HTML:

1. Parse DOM
2. Confirm page title contains “Results by event”
3. For each sport section header:
   - Extract sport label (exact text)
4. Under each sport section:
   - Extract all anchor tags with href matching `/results/\d+`
5. For each event link, emit:
   - edition_id
   - year (from config mapping)
   - sport_label
   - event_label (anchor text)
   - result_id
   - result_url (absolute)

Validation rules:
- All result URLs must match regex
- No duplicate result_id within the same edition

Output:

data_raw/olympedia/index/edition_<edition_id>_events.json

---

### 5.3 Fetch and Cache All Event Result Pages

For each event inventory record:

1. GET result_url
2. Save HTML to:
   data_raw/olympedia/html/results_<result_id>.html
3. Hash and append to manifest
4. Log failures; **fail build if any failures exist**

---

### 5.4 Parse Event Pages (Core Extraction)

Input: one `results_<result_id>.html`

#### 5.4.1 Extract Metadata

- `year`: from edition mapping
- `sport`: breadcrumb element immediately before event title
- `event`: page `<h1>` text
  - If trailing numeric counter exists (e.g. "Downhill, Men 1"), strip it

#### 5.4.2 Locate the Results Table

Select the first `<table>` satisfying:
- Header contains "Pos"
- Header contains "NOC"
- Header contains "Competitor" OR "Team"

If multiple tables match:
- Choose the one with the highest count of rows containing a valid NOC

#### 5.4.3 Extract Placement Rows

For each row in the selected table:

1. Identify NOC column
   - Must contain an `<a>` tag with text matching `[A-Z]{3}`
   - If no such anchor exists, **discard row** (filters roster rows)
2. Extract placement from "Pos" column
   - Preserve exact string (e.g. `1`, `=11`, `DNF`, `DNS`)
3. Detect medal label in row text:
   - Gold / Silver / Bronze
4. Construct `medal_or_placement`:
   - Medalist: `placement|Gold` (or Silver/Bronze)
   - Non‑medalist: `placement`

Emit record:

- year
- noc
- sport
- event
- medal_or_placement
- edition_id
- result_id
- source_url

Output per event:

data_intermediate/event_<result_id>.json

---

### 5.5 Build Canonical Dataset

1. Concatenate all `event_*.json`
2. Output:
   - Parquet
   - Gzipped CSV

Canonical column order:

`year, noc, sport, event, medal_or_placement, edition_id, result_id, source_url`

---

## 6. Deduplication and Conflict Rules

Natural key:

(year, sport, event, noc, medal_or_placement)

Rules:

1. Exact duplicates → drop and log to `duplicates_exact.csv`
2. Same (year, sport, event, noc) with different placements →
   - Write to `conflicts_multiple_placements.csv`
   - **Fail build**

---

## 7. Validation and Verification

### 7.1 Medal Sanity Checks

For each (year, sport, event):

- Gold count must equal 1
- Silver count must equal 1
- Bronze count must be >= 1

Output:

data_final/medal_counts_by_event.csv

Fail build on violation.

---

### 7.2 Source Coverage Report

For each result_id:

- Number of rows emitted
- Raw HTML present
- SHA‑256 hash

Output:

data_final/source_coverage_report.csv

---

## 8. Makefile Targets

Provide these targets:

- fetch_indexes
- parse_indexes
- fetch_events
- parse_events
- build_dataset
- validate
- all

Each target:
- Logs to `logs/<target>_<timestamp>.log`
- Exits non‑zero on failure

---

## 9. Required Edge Case Handling

- Tied placements (e.g. `=11`) preserved verbatim
- DNF / DNS / DSQ preserved
- Team sports roster rows filtered via NOC‑anchor rule
- Event title numeric suffix normalized

---

## 10. Completion Criteria

This TODO is complete when:

- All six Winter Games are present
- Every event page is traceable to raw HTML
- Medal counts pass sanity checks
- No silent drops or unresolved conflicts exist

This dataset is now safe to feed into modeling and optimization layers.

