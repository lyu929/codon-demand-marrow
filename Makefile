# Convenience targets. Everything here is a thin wrapper over `codon-demand`
# or pytest, so nothing depends on make being installed.

PY ?= python
CONFIG ?= config/default.yaml

.PHONY: help install fetch run figures tables test lint format check clean clean-all

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## install the package with clustering and dev extras
	$(PY) -m pip install -e ".[cluster,dev]"

fetch:  ## download the input files (~1.3 GB, once)
	codon-demand -c $(CONFIG) fetch

run:  ## run the full pipeline, reusing cached stages
	codon-demand -c $(CONFIG) run

figures:  ## redraw the figures from cached results
	codon-demand -c $(CONFIG) figures

tables:  ## rewrite the result tables
	codon-demand -c $(CONFIG) tables

test:  ## run the test suite
	$(PY) -m pytest

lint:  ## check style and formatting
	ruff check .
	ruff format --check .

format:  ## apply formatting and safe fixes
	ruff check --fix .
	ruff format .

check: lint test  ## lint and test, what CI runs

clean:  ## drop cached stage artifacts
	codon-demand -c $(CONFIG) clean

clean-all: clean  ## also drop generated figures and tables
	rm -rf figures tables
