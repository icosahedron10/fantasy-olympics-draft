# GOALS
The North Star goal represents the guiding star, a goal that will not change throughout development.

## North star
- Build a clean, event-level Winter Olympics dataset from Olympedia with canonical row schema: (year, NOC, sport, event, medal_or_placement)

## Completed goals

1. ~~Set up repository structure and configuration~~ ✓
	 - Directory structure created: data_raw/olympedia/{html,index}, data_intermediate/, data_final/, src/, logs/, docs/
	 - config.yml created with edition mappings and rate limiting
	 - Makefile created with all required targets

2. ~~Fetch and parse edition index pages~~ ✓
	 - All 6 edition index pages fetched and cached
	 - manifest.csv tracks all fetched files with SHA-256 hashes
	 - 557 total events extracted across 6 Olympics (15 sports each)
	 - Event inventory JSON files created for each edition

## Current goals (tight scope)

1. Fetch and parse event result pages
	 - Acceptance criteria:
		 - GET each result_url from event inventory
		 - Raw HTML saved to data_raw/olympedia/html/results_{result_id}.html with manifest entry
		 - Parsed data saved to data_intermediate/event_{result_id}.json
		 - Each record contains: year, noc, sport, event, medal_or_placement, edition_id, result_id, source_url
		 - NOC extracted from anchor tag matching [A-Z]{3}; rows without valid NOC anchor discarded
		 - Placements preserved verbatim (1, =11, DNF, DNS, DSQ); medals formatted as "placement|Gold"
	 - Notes: Select table with headers containing "Pos", "NOC", and "Competitor" or "Team"; strip trailing numeric suffix from event titles

2. Build and validate canonical dataset
	 - Acceptance criteria:
		 - Concatenate all event_*.json into olympedia_winter_2002_2022_event_noc_placements.parquet and .csv.gz
		 - Column order: year, noc, sport, event, medal_or_placement, edition_id, result_id, source_url
		 - Exact duplicates logged to duplicates_exact.csv and dropped
		 - Conflicting placements for same (year, sport, event, noc) logged to conflicts_multiple_placements.csv and fail build
		 - Medal sanity: each (year, sport, event) has exactly 1 Gold, 1 Silver, >=1 Bronze
		 - source_coverage_report.csv generated with row counts, HTML presence, SHA-256 per result_id
		 - All six Winter Games present; every event traceable to raw HTML; no silent drops
	 - Notes: Natural key is (year, sport, event, noc, medal_or_placement)
