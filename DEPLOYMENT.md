# Deployment & troubleshooting

This is the backend repository. The frontend lives in the sibling repository
`research-gap-detection-front` (checked out next to this one).

## Local development

### Backend (this repository)

```bash
uv sync                                          # install deps (Python 3.14)
POSTGRES_DB= uv run python manage.py migrate     # SQLite (omit POSTGRES_* env)
make run                                          # runserver on :8000
make test                                         # pytest (SQLite, coverage >= 80)
make schema                                       # write openapi/schema.json
uv run python manage.py seed_demo                 # demo user + project + data
```

`make infra` starts Postgres + Redis via `docker compose` (this repo's
`docker-compose.yml`); `docker compose up --build` runs the app + worker too. By
default the stack uses a remote LLM API (set `LLM_MODEL` + the provider key in
`.env`) — no local model required. To run a local model instead, use
`make infra-local` (or `docker compose --profile local-llm up`) and set
`LLM_MODEL=openai/<model>` + `LLM_API_BASE=http://ollama:11434/v1`. The test
suite and `seed_demo` run on SQLite with no external services.

### Frontend (sibling repository)

```bash
cd ../research-gap-detection-front
corepack yarn install
corepack yarn dev          # Vite on :3000, proxies /api -> :8000
```

After any serializer/endpoint change here, run `make schema`, copy
`openapi/schema.json` into the frontend repo's `openapi/`, and run
`corepack yarn openapi:gen` there; commit the regenerated `src/api/generated/`.
Each repo's CI guards this (backend: schema-drift; frontend: client-drift).

### Browser end-to-end

With both servers running and `seed_demo` applied, from the frontend repo:

```bash
node_modules/.bin/playwright install chromium    # first time
node e2e/smoke.mjs                               # screenshots in /tmp/rgd-e2e
```

## Production notes

- Set a real `DJANGO_SECRET_KEY`, `DJANGO_DEBUG=0`, and `DJANGO_ALLOWED_HOSTS`.
- Provide `POSTGRES_*` so the app uses Postgres/pgvector instead of SQLite.
- Set `LANGGRAPH_CHECKPOINT_DSN` (a Postgres DSN) so agent run pause/resume
  survives across the web and Celery-worker processes.
- Set `LLM_MODEL` (any LiteLLM model id; no default) and the matching provider
  key (`OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY`). For a
  self-hosted/local model use `LLM_MODEL=openai/<name>` and set `LLM_API_BASE`.
- Run a Celery worker (`celery -A core worker`) and Redis broker; do not rely on
  `CELERY_TASK_ALWAYS_EAGER` in production.

## Troubleshooting

- **Frontend type error after a backend change** — the committed OpenAPI client
  is stale. Run `make schema`, copy `openapi/schema.json` to the frontend repo,
  run `yarn openapi:gen`, and rebuild. CI's drift jobs guard this.
- **Agent run fails immediately** — the LLM is unreachable. For local models start
  Ollama (`make infra`) and pull one; for hosted models check `LLM_MODEL` and the
  provider API key.
- **`uv: command not found`** — install with
  `curl -LsSf https://astral.sh/uv/install.sh | sh` and add `~/.local/bin` to PATH.
- **Topic labels look like `0_any_to_...`** — fixed in
  `mapping/services/text_utils.py`; re-run the mapping job to relabel clusters.
