# research-gap-detection

Backend API for a **Multi-Agent System for Research Gap Detection and Prioritization in Scientific Literature**. This repository provides the ingestion layer foundation that downstream agents consume to surface under-explored areas in academic corpora.

## Stack

- Python 3.14, managed with [uv](https://docs.astral.sh/uv/)
- Django 6 + Django REST Framework
- drf-spectacular (OpenAPI 3 / Swagger / ReDoc)
- PostgreSQL 18 (SQLite fallback for local dev)
- Gunicorn, Docker (multistage) + docker-compose
- httpx, feedparser, rapidfuzz, tenacity

## Project layout

```
core/          Django project (settings, urls, wsgi)
ingestion/     Corpus retrieval & ingestion app
  connectors/  OpenAlex and arXiv clients
  normalization.py  field canonicalization
  dedup.py          three-layer dedup (DOI → title → fuzzy)
  filters.py        year / abstract filters
  services.py       fan-out orchestration
  views.py          DRF endpoint
  tests/
```

## Ingestion layer

The first module implemented is the **Corpus Retrieval and Ingestion Layer**, responsible for retrieval, normalization, filtering, and deduplication across academic sources.

- Connectors: **OpenAlex** (cursor pagination, polite pool via `mailto`) and **arXiv** (Atom feed, 3s rate limit)
- Normalization: `title`, `abstract`, `authors`, `year`, `source`, `doi`, `keywords`, `url`
- Deduplication, in order:
  1. Exact DOI match
  2. Exact normalized-title match (case/punctuation-insensitive)
  3. Fuzzy title similarity (`rapidfuzz.token_set_ratio >= 92`) blocked by `(year, first-author-last-name)` and gated by author overlap
- Filtering by year range and minimum abstract length
- Optional persistence to `ingestion.Document` (`update_or_create` keyed on `(source, external_id)`)

## API

| Method | Path | Purpose |
|--------|------|---------|
| POST   | `/api/ingest/search/` | Run a multi-source query, normalize, dedupe, optionally persist |
| GET    | `/api/docs/`          | Swagger UI |
| GET    | `/api/redoc/`         | ReDoc |
| GET    | `/api/schema/`        | OpenAPI schema |

### Request body

```json
{
  "query": "research gap detection",
  "sources": ["openalex", "arxiv"],
  "limit": 50,
  "dedupe": true,
  "persist": true,
  "year_min": 2020,
  "year_max": 2026,
  "require_abstract": false
}
```

### Response

```json
{
  "documents": [ { "source": "...", "title": "...", "doi": "...", ... } ],
  "per_source_counts": { "openalex": 25, "arxiv": 18 },
  "filtered_out": 4,
  "duplicates_collapsed": 7,
  "persisted": 32
}
```

## Local development

```bash
uv sync
uv run python manage.py migrate
uv run python manage.py runserver
```

Environment variables (all optional in dev):

- `DJANGO_SECRET_KEY`, `DJANGO_DEBUG`, `DJANGO_ALLOWED_HOSTS`
- `DJANGO_CORS_ALLOWED_ORIGINS` — comma-separated origins for the React dev server (defaults to `http://localhost:3000,http://127.0.0.1:3000`; requires `django-cors-headers`)
- `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_HOST`, `POSTGRES_PORT`
- `OPENALEX_MAILTO` — email for OpenAlex polite pool

## Frontend

The UI lives in a sibling checkout: **`../research-gap-detection-front`** (absolute path on this machine: `/home/rodrigo/Documents/research-gap-detection-front`). Run Django on `127.0.0.1:8000`, then start Vite on port 3000; the frontend proxies `/api` to that origin. See the frontend README for `BACKEND_ORIGIN` and optional live OpenAPI codegen.

## Docker

```bash
docker compose up --build
```

Builds the multistage image and starts `app` (Gunicorn) + `db` (Postgres 18).

## Tests

```bash
uv run python manage.py test ingestion
```

Covers normalization, three-layer dedup, both connectors (mocked via `httpx.MockTransport`), and the search endpoint.

## Roadmap

The ingestion layer is the foundation. Planned downstream modules:

- Asynchronous ingestion jobs (Celery + `IngestionJob` state machine)
- Embedding-based semantic deduplication
- Multi-agent orchestration for gap detection and prioritization
