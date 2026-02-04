# Olympedia Winter Olympics Data Pipeline
# Targets for extracting, parsing, and validating event-level data

PYTHON := python
SRC_DIR := src
LOG_DIR := logs
TIMESTAMP := $(shell date +%Y%m%d_%H%M%S)

.PHONY: all fetch_indexes parse_indexes fetch_events parse_events build_dataset validate clean

# ------------------------------------------------------------------------------
# Main target: run the complete pipeline
# ------------------------------------------------------------------------------
all: fetch_indexes parse_indexes fetch_events parse_events build_dataset validate

# ------------------------------------------------------------------------------
# Fetch edition index pages from Olympedia
# ------------------------------------------------------------------------------
fetch_indexes:
	@mkdir -p $(LOG_DIR)
	$(PYTHON) $(SRC_DIR)/fetch_indexes.py 2>&1 | tee $(LOG_DIR)/fetch_indexes_$(TIMESTAMP).log
	@if [ $${PIPESTATUS[0]} -ne 0 ]; then exit 1; fi

# ------------------------------------------------------------------------------
# Parse edition index pages to extract event inventory
# ------------------------------------------------------------------------------
parse_indexes:
	@mkdir -p $(LOG_DIR)
	$(PYTHON) $(SRC_DIR)/parse_indexes.py 2>&1 | tee $(LOG_DIR)/parse_indexes_$(TIMESTAMP).log
	@if [ $${PIPESTATUS[0]} -ne 0 ]; then exit 1; fi

# ------------------------------------------------------------------------------
# Fetch all event result pages
# ------------------------------------------------------------------------------
fetch_events:
	@mkdir -p $(LOG_DIR)
	$(PYTHON) $(SRC_DIR)/fetch_events.py 2>&1 | tee $(LOG_DIR)/fetch_events_$(TIMESTAMP).log
	@if [ $${PIPESTATUS[0]} -ne 0 ]; then exit 1; fi

# ------------------------------------------------------------------------------
# Parse event result pages to extract placements
# ------------------------------------------------------------------------------
parse_events:
	@mkdir -p $(LOG_DIR)
	$(PYTHON) $(SRC_DIR)/parse_events.py 2>&1 | tee $(LOG_DIR)/parse_events_$(TIMESTAMP).log
	@if [ $${PIPESTATUS[0]} -ne 0 ]; then exit 1; fi

# ------------------------------------------------------------------------------
# Build canonical dataset from parsed events
# ------------------------------------------------------------------------------
build_dataset:
	@mkdir -p $(LOG_DIR)
	$(PYTHON) $(SRC_DIR)/build_dataset.py 2>&1 | tee $(LOG_DIR)/build_dataset_$(TIMESTAMP).log
	@if [ $${PIPESTATUS[0]} -ne 0 ]; then exit 1; fi

# ------------------------------------------------------------------------------
# Validate dataset integrity and medal counts
# ------------------------------------------------------------------------------
validate:
	@mkdir -p $(LOG_DIR)
	$(PYTHON) $(SRC_DIR)/validate.py 2>&1 | tee $(LOG_DIR)/validate_$(TIMESTAMP).log
	@if [ $${PIPESTATUS[0]} -ne 0 ]; then exit 1; fi

# ------------------------------------------------------------------------------
# Clean generated files (preserves raw HTML cache)
# ------------------------------------------------------------------------------
clean:
	rm -rf data_intermediate/*.json
	rm -rf data_final/*.parquet data_final/*.csv.gz data_final/*.csv
	rm -rf $(LOG_DIR)/*.log
