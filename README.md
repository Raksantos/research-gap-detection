# research-gap-detection

Backend API for a **Multi-Agent System for Research Gap Detection and Prioritization in Scientific Literature**. This repository provides the ingestion layer foundation that downstream agents consume to surface under-explored areas in academic corpora.

## Stack

- Python 3.14, managed with [uv](https://docs.astral.sh/uv/)
- Django 6 + Django REST Framework
- drf-spectacular (OpenAPI 3 / Swagger / ReDoc)
- PostgreSQL 18 (SQLite fallback for local dev)
- Celery 5.6 + Redis 7 (async mapping jobs)
- BERTopic + sentence-transformers (`all-MiniLM-L6-v2`) for clustering
- Gunicorn, Docker (multistage) + docker-compose
- httpx, feedparser, rapidfuzz, tenacity

## Project layout

```
core/          Django project (settings, urls, wsgi, celery)
ingestion/     Corpus retrieval & ingestion app
  connectors/  OpenAlex and arXiv clients
  normalization.py  field canonicalization
  dedup.py          three-layer dedup (DOI → title → fuzzy)
  filters.py        year / abstract filters
  services.py       fan-out orchestration
  views.py          DRF endpoint
  tests/
mapping/       Research space mapping app (Etapa 2)
  services/    embed, cluster, extract, graph, pipeline orchestrator
  tasks.py     Celery task wrapping the pipeline
  views.py     DRF endpoints (run, jobs, topics, entities, cooccurrences, summary)
  management/commands/  embed_documents, cluster_documents, extract_entities,
                        build_cooccurrences, run_mapping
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

## Mapping layer (Etapa 2)

The second module is the **Research Space Mapping Agent**. It turns an ingested corpus into a structured view of the field: topic clusters, ranked methods/datasets/tasks/metrics, and an entity co-occurrence graph — the payload consumed downstream by the gap-detection agent.

**Pipeline stages (one `MappingJob` per run):**

1. **Embed** — `sentence-transformers` over `title + abstract`, cached in `DocumentEmbedding` (no re-embedding on re-runs).
2. **Cluster** — BERTopic (configurable `min_topic_size`, `top_n_words`), persists `Cluster` + `DocumentCluster`.
3. **Extract** — regex-based dictionary matching over titles/abstracts, producing `Entity` (`method`/`dataset`/`task`/`metric`) and `DocumentEntity` links.
4. **Co-occurrence** — `itertools.combinations` over entities per document, persisted as `CoOccurrence` edges scoped to the job.

The `MappingJob.document_filter` stores both the request filter (`source`, `limit`) and the resolved `document_ids`, so entity rankings in the summary endpoint are scoped to exactly the documents that participated in the job.

**Execution modes:**

- **Async (default)** — `POST /api/mapping/run/` creates a job and dispatches `mapping.run_mapping_job` to Celery; clients poll `GET /api/mapping/jobs/{id}/`.
- **Sync** — `uv run python manage.py run_mapping --sync` runs the pipeline in-process (handy for local debugging without Redis).
- **Per-stage** — individual commands (`embed_documents`, `cluster_documents`, `extract_entities`, `build_cooccurrences`) for granular re-runs.

## API

| Method | Path | Purpose |
|--------|------|---------|
| POST   | `/api/ingest/search/`                     | Run a multi-source query, normalize, dedupe, optionally persist |
| POST   | `/api/mapping/run/`                       | Create MappingJob + dispatch async pipeline (202) |
| GET    | `/api/mapping/jobs/`                      | List MappingJobs (newest first, filter by status) |
| GET    | `/api/mapping/jobs/{id}/`                 | Full job payload (status, stats, error) |
| GET    | `/api/mapping/jobs/{id}/summary/`         | Consolidated summary: topics + top entities + co-occurrences |
| GET    | `/api/mapping/topics/`                    | Cluster list (optional `job_id`; defaults to latest success) |
| GET    | `/api/mapping/entities/`                  | Global entity ranking (filter by `type`) |
| GET    | `/api/mapping/cooccurrences/`             | Co-occurrence edges (optional `job_id`, `min_weight`) |
| GET    | `/api/docs/`                              | Swagger UI |
| GET    | `/api/redoc/`                             | ReDoc |
| GET    | `/api/schema/`                            | OpenAPI schema |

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
- `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND` — default to `redis://localhost:6379/0`
- `CELERY_TASK_ALWAYS_EAGER=1` — run tasks in-process (test harness / no-Redis dev)

### Celery worker

```bash
docker compose up -d redis                       # or run Redis however you like
uv run celery -A core worker -l INFO --pool=solo # dev worker
```

`docker compose up --build` also starts a `worker` service alongside `app`, `db`, and `redis`.

## Frontend

The UI lives in a sibling checkout: **`../research-gap-detection-front`** (absolute path on this machine: `/home/rodrigo/Documents/research-gap-detection-front`). Run Django on `127.0.0.1:8000`, then start Vite on port 3000; the frontend proxies `/api` to that origin. See the frontend README for `BACKEND_ORIGIN` and optional live OpenAPI codegen.

## Docker

```bash
docker compose up --build
```

Starts `app` (Gunicorn), `db` (Postgres 18), `redis` (7.4), and `worker` (Celery). All four are needed to exercise the async mapping pipeline end-to-end.

## Tests

```bash
uv run python manage.py test                # full suite
uv run python manage.py test ingestion      # ingestion only
uv run python manage.py test mapping        # mapping only
```

Mapping tests run with Celery in eager mode (no Redis required) and mock ML collaborators (embedder, clusterer) via fakes — the test suite exercises the full pipeline orchestrator, the Celery task, and all DRF endpoints without loading real models.

## Roadmap

With ingestion and mapping in place, the next modules are:

- Gap detection agent consuming `/api/mapping/jobs/{id}/summary/`
- Semantic deduplication on top of the existing dedup layers
- Multi-agent orchestration for gap prioritization
