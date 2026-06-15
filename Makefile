PYTHON ?= uv run python
PYTEST ?= uv run pytest
TEST_PATHS ?= accounts/tests/ projects/tests/ ingestion/tests/ mapping/tests/ gaps/tests/ feasibility/tests/ agents/tests/
TEST_COV_APPS ?= accounts projects ingestion mapping gaps feasibility agents
TEST_PARALLEL ?= auto
TEST_COV_FAIL_UNDER ?= 80
TEST_DB_ENV ?= POSTGRES_DB= POSTGRES_USER= POSTGRES_PASSWORD= POSTGRES_HOST= POSTGRES_PORT=
COV_ARGS = $(foreach app,$(TEST_COV_APPS),--cov=$(app))

.PHONY: format db run development down migrate makemigrations restart_db restart_project restart test test_django test_serial test_postgres

format:
	ruff format .

db:
	docker compose up -d db

run:
	python3 manage.py runserver localhost:8000

development:
	docker compose up --build

down:
	docker compose down

migrate:
	python3 manage.py migrate


makemigrations:
	python3 manage.py makemigrations

test:
	$(TEST_DB_ENV) $(PYTEST) --ds=core.settings -n $(TEST_PARALLEL) -s --disable-warnings $(TEST_PATHS) $(COV_ARGS) --cov-report=term-missing --cov-fail-under=$(TEST_COV_FAIL_UNDER)

test_django:
	$(TEST_DB_ENV) $(PYTHON) manage.py test --parallel $(TEST_PARALLEL)

test_serial:
	$(TEST_DB_ENV) $(PYTEST) --ds=core.settings -s --disable-warnings $(TEST_PATHS)

test_postgres:
	$(PYTEST) --ds=core.settings -n $(TEST_PARALLEL) -s --disable-warnings $(TEST_PATHS) $(COV_ARGS) --cov-report=term-missing --cov-fail-under=$(TEST_COV_FAIL_UNDER)

restart_db:
	docker compose down
	docker compose up -d db

restart_project:
	python3 manage.py migrate
	python3 manage.py runserver localhost:8000

restart:
	make restart_db && sleep 2 && make restart_project

infra:
	docker compose up -d db redis ollama