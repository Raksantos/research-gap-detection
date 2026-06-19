# =============================================================================
# Research Gap Detection — backend
# Run `make` or `make help` to list the available targets.
# =============================================================================

PYTHON ?= uv run python
PYTEST ?= uv run pytest
RUFF   ?= uv run ruff

TEST_PATHS         ?= accounts/tests/ projects/tests/ ingestion/tests/ mapping/tests/ gaps/tests/ feasibility/tests/ agents/tests/ evaluation/tests/
TEST_COV_APPS      ?= accounts projects ingestion mapping gaps feasibility agents evaluation
TEST_PARALLEL      ?= auto
TEST_COV_FAIL_UNDER ?= 80
TEST_DB_ENV        ?= POSTGRES_DB= POSTGRES_USER= POSTGRES_PASSWORD= POSTGRES_HOST= POSTGRES_PORT=
COV_ARGS            = $(foreach app,$(TEST_COV_APPS),--cov=$(app))

.DEFAULT_GOAL := help

.PHONY: help install run seed migrate makemigrations \
        format lint check \
        test test-serial test-django test-postgres \
        schema \
        infra infra-local db development down restart restart-db restart-project

# --- Help --------------------------------------------------------------------
help: ## Show this help
	@grep -hE '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "} {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

# --- Setup & run -------------------------------------------------------------
install: ## Install dependencies (uv sync)
	uv sync

run: ## Run the dev server on :8000
	$(PYTHON) manage.py runserver localhost:8000

seed: ## Seed the demo dataset (user, project, corpus, gaps, run)
	$(PYTHON) manage.py seed_demo

migrate: ## Apply database migrations
	$(PYTHON) manage.py migrate

makemigrations: ## Create migrations from model changes
	$(PYTHON) manage.py makemigrations

# --- Quality -----------------------------------------------------------------
format: ## Format code (ruff format)
	$(RUFF) format .

lint: ## Lint code (ruff check)
	$(RUFF) check .

check: lint test ## Lint, then run the test suite

# --- Tests -------------------------------------------------------------------
test: ## Run the test suite with coverage (parallel, SQLite)
	$(TEST_DB_ENV) $(PYTEST) --ds=core.settings -n $(TEST_PARALLEL) -s --disable-warnings $(TEST_PATHS) $(COV_ARGS) --cov-report=term-missing --cov-fail-under=$(TEST_COV_FAIL_UNDER)

test-serial: ## Run the test suite serially (no coverage gate)
	$(TEST_DB_ENV) $(PYTEST) --ds=core.settings -s --disable-warnings $(TEST_PATHS)

test-django: ## Run tests via Django's test runner
	$(TEST_DB_ENV) $(PYTHON) manage.py test --parallel $(TEST_PARALLEL)

test-postgres: ## Run the test suite against Postgres (no SQLite override)
	$(PYTEST) --ds=core.settings -n $(TEST_PARALLEL) -s --disable-warnings $(TEST_PATHS) $(COV_ARGS) --cov-report=term-missing --cov-fail-under=$(TEST_COV_FAIL_UNDER)

# --- API contract ------------------------------------------------------------
schema: ## Regenerate the OpenAPI schema (openapi/schema.json)
	@mkdir -p openapi
	$(PYTHON) manage.py spectacular --file openapi/schema.json

# --- Docker / infrastructure -------------------------------------------------
infra: ## Start Postgres + Redis (remote LLM) in Docker
	docker compose up -d db redis

infra-local: ## Start Postgres + Redis + a local Ollama model server
	docker compose --profile local-llm up -d db redis ollama

db: ## Start only Postgres in Docker
	docker compose up -d db

development: ## Build and start the full stack in Docker
	docker compose up --build

down: ## Stop the Docker stack
	docker compose down

restart-db: ## Recreate the Postgres container
	docker compose down
	docker compose up -d db

restart-project: ## Migrate, then run the dev server
	$(PYTHON) manage.py migrate
	$(PYTHON) manage.py runserver localhost:8000

restart: restart-db ## Recreate the DB, then migrate and run
	@sleep 2
	$(MAKE) restart-project
