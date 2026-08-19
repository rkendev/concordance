# concordance
#
# make eval   prints nDCG@10 and recall@50 over the 648 test queries
# make probe  prints the determinism probe
#
# The pipeline is ordered: embed once to a cache, build three indexes from that
# one cache, retrieve, then score from stored runs. Scoring never re-runs
# retrieval, so any published number is reproducible from artifacts.

SHELL := /bin/bash
UV := uv run
export PYTHONUNBUFFERED := 1

.PHONY: help setup db-up db-down embed index retrieve eval probe all check fmt clean

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-12s %s\n", $$1, $$2}'

setup: ## install dependencies and hooks
	uv sync --extra dev
	$(UV) pre-commit install

db-up: ## start the probe database
	@test -f .env || cp .env.example .env
	set -a; . ./.env; set +a; docker compose up -d --wait

db-down: ## stop the probe database
	set -a; . ./.env; set +a; docker compose down

embed: ## check embedding determinism, then build the vector cache
	$(UV) python -u -m concordance.embed

index: ## build the three indexes from the cache
	set -a; . ./.env; set +a; $(UV) python -u -m concordance.index

retrieve: ## run the test queries against every build
	set -a; . ./.env; set +a; $(UV) python -u -m concordance.retrieve

eval: ## score stored runs and write per-query results
	$(UV) python -u -m concordance.evaluate

probe: ## the determinism probe
	set -a; . ./.env; set +a; $(UV) python -u -m concordance.probe

all: db-up embed index retrieve eval probe ## the whole pipeline from scratch

check: ## lint, types, tests
	$(UV) pre-commit run --all-files
	$(UV) mypy
	$(UV) pytest -q

fmt: ## format and autofix
	$(UV) ruff format src tests
	$(UV) ruff check --fix src tests

clean: ## remove generated artifacts, keeping the corpus
	rm -rf data/embeddings data/runs results/per_query results/top10
	rm -f results/summary.json results/probe.json
