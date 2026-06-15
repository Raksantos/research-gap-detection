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
  connectors/  Semantic Scholar, OpenAlex, arXiv, ACL Anthology clients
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
gaps/          Gap detection agent (Etapa 3)
  services/    rarity (NPMI), phrase_extraction (regex), llm_client (Ollama),
               report (auditable explanation read-model), pipeline orchestrator
  tasks.py     Celery task wrapping the pipeline
  views.py     DRF endpoints (run, jobs, gaps list, gap detail, report)
  tests/
feasibility/   Feasibility assessment agent (Etapa 4)
  services/    external API clients, heuristics, LLM tier estimators,
               pipeline orchestrator
  views.py     DRF endpoints (sync assess, list, detail)
  tests/
agents/        Multi-agent orchestration (Etapa 5)
  graphs/      LangGraph state graphs (gap_detection, feasibility, end_to_end),
               nodes, checkpoint, shared state
  tools.py, tools_research.py  pipeline stages exposed as agent tools
  writer/reviewer/researcher/prioritizer  specialized agents
  runner.py    run lifecycle (start/resume, HITL pause), run metrics
  views.py     DRF endpoints (runs create/list/detail, resume)
  tests/
evaluation/    Evaluation harness (Etapa 6)
  metrics.py   tie-safe rank correlation (scipy), precision/recall, MAP, nDCG
  strategies.py  ranking strategies: full system + baselines/ablations
  services.py  evaluate_job: descriptive divergence + label-gated quality
  models.py    ExpertLabel (ground truth), EvaluationRun (persisted metrics)
  management/commands/  evaluate_job
  views.py     DRF endpoints (run, runs list/detail, labels upsert/list)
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

## Gap detection layer (Etapa 3)

The third module is the **Gap Detection Agent**. It consumes a successful `MappingJob` and produces a list of candidate research gaps, combining a rarity heuristic over the entity co-occurrence graph with LLM classification (Ollama) for implicit gap signals and natural-language summaries.

**Pipeline stages (one `GapDetectionJob` per run):**

1. **Rarity** — NPMI-inverted score over `CoOccurrence` edges; keeps pairs whose entities are individually popular but rarely co-occur (`method × task`, `method × dataset`).
2. **Phrase extraction** — regex sweep over abstracts for `future_work`, `limitation`, `underexplored`, `remains_unclear` patterns.
3. **LLM classification (Ollama, mandatory)** — every abstract is classified for implicit gap language; results cached in `LLMResponseCache` keyed by `sha256(model + prompt_version + payload)` so re-runs over the same corpus skip the network entirely. Failure to reach Ollama after 3 retries fails the job.
4. **Merge & type** — for each rare pair, evidence rows are collected from regex hits plus LLM phrases on the support documents. Type is assigned by fixed priority: `future_work` > `limitation` > `underexplored`/`remains_unclear` > LLM-implicit-only > `rare_combination`.
5. **LLM summary** — one summary call per surviving gap produces `summary` + `rationale`.

**Ollama setup:**

```bash
docker compose up -d ollama
docker compose exec ollama ollama pull llama3.2:3b
```

The model is **not** baked into the image — pull it once after the first `docker compose up`. Default model is `llama3.2:3b` (Q4, ~2 GB VRAM); override via `OLLAMA_MODEL`.

## Feasibility assessment layer (Etapa 4)

The fourth module consumes a successful `GapDetectionJob` and writes one `FeasibilityAssessment` per `Gap`. It combines deterministic evidence checks with mandatory LLM classification:

1. **Dataset availability** — direct dataset entities score highest; otherwise Hugging Face dataset search is used and cached in `ExternalLookupCache`.
2. **Benchmark availability** — curated dataset/metric pairs such as `SQuAD/F1`, `GLUE/accuracy`, `HumanEval/pass@1`.
3. **Framework availability** — curated method/framework mapping first, then cached GitHub repository search.
4. **Cost and complexity tiers** — Ollama classifies each as `low`, `med`, or `high`; tiers map to feasibility scores.
5. **Justification** — Ollama generates the final paragraph from all sub-scores and matched evidence.

The endpoint is synchronous by design:

```bash
curl -XPOST http://localhost:8000/api/feasibility/assess/ \
  -H 'Content-Type: application/json' \
  -d '{"gap_detection_job_id": 7, "max_gaps": 50}'
```

Use `force_refresh: true` to bypass LLM and external caches. External API failures degrade gracefully; Ollama failures fail the request. Optional `GITHUB_TOKEN` raises GitHub Search rate limits, and `HUGGINGFACE_TOKEN` is available for private datasets.

## Agent orchestration (Etapa 5)

The fifth module is the **stateful multi-agent orchestration layer** (LangGraph). It runs the four pipeline stages as a single graph with a checkpoint store, so a run can pause for human review and resume from where it stopped. Each stage above is exposed as an agent tool (`run_mapping`, `run_gap_detection`, `run_feasibility`, `run_prioritization`, `run_explanation`); the orchestration is the default path, not a flag-gated extra.

**End-to-end graph:** `mapping → gap_detection → [HITL gap_approval] → feasibility → prioritize → explanation`.

- **HITL gap_approval** — when `config.hitl.gap_approval` is set, the graph interrupts after detection and surfaces the candidate gaps. The run goes to `awaiting_human_review`; `POST /api/agents/runs/{id}/resume/` supplies the approved gap ids and continues. State persists in Postgres via the LangGraph checkpointer, so the worker is free while paused.
- **explanation** — the terminal stage assembles the auditable report (see below) and records a compact digest (confidence summary + metrics) into the run stats.

```bash
curl -XPOST http://localhost:8000/api/agents/runs/ \
  -H 'Content-Type: application/json' \
  -d '{"graph": "end_to_end", "project_id": 1,
       "config": {"mapping_job_id": 4, "gap_detection_job_id": 7,
                  "hitl": {"gap_approval": true}}}'
```

**Auditable report (the paper's "Explanation" stage).** `GET /api/gaps/jobs/{id}/report/` is a live read-model that joins each candidate opportunity to its prioritization, feasibility assessment, a confidence label, and the corpus evidence behind it:

- **Confidence / abstention** — each opportunity carries a `confidence` of `high`/`medium`/`low`/`abstain`, derived from corpus support and extracted-evidence strength. The system abstains when there is neither support nor evidence, rather than emitting an unsupported recommendation (governance, paper §IX).
- **Facts vs. inferred** — `extracted_facts` (verbatim corpus quotes) are kept distinct from the `inferred` opportunity (LLM `summary`/`rationale`) so a reviewer can tell apart what the corpus states from what the system proposes.
- **Operational metrics** (paper §VIII.B) — the report's `metrics` block reports `runtime_seconds`, gap/assessment/ranked counts, abstained count, and the preserved per-stage `pipeline_stats`. Run-level metrics (`runtime_seconds`, `stages_completed`) are also on the agent-run payload. LLM token cost is not tracked yet and is omitted rather than estimated.

## Evaluation harness (Etapa 6)

The sixth module is the **evaluation harness** (paper Section VIII). It does not
change the pipeline; it measures it. Given a successful `GapDetectionJob`, it
re-ranks the same gaps under several strategies and reports how they compare,
splitting the output into two honestly separated parts:

- **descriptive** (no labels needed) — how far each baseline/ablation diverges
  from the full system, via tie-corrected rank correlation over all gaps. A run
  with no expert labels still returns this instead of zeros that look like failure.
- **quality** (needs expert labels) — rank correlation against expert relevance
  (Spearman / Kendall τ, paper Section VIII.B) plus `precision@k`, `recall@k`,
  `MAP`, and `nDCG@k`, computed over the labeled subset only.

**Strategies compared (paper Section VIII.C):**

- `full_system` — the system under test (real prioritizer weighting).
- `retrieval_only` — *proxy* for the retrieval-only baseline: rank detected gaps
  by raw corpus support (a true retrieval baseline produces no gaps at all).
- `no_feasibility` — ablation: the real prioritizer with the feasibility term
  removed and remaining weights renormalised.
- `no_prioritization` — ablation: the gap-detection output order (by rarity).
- `single_agent` — single-prompt LLM baseline, **deferred** (needs an LLM call);
  surfaced under `deferred_strategies`, not silently dropped.

Correlations use `scipy.stats` (tie-corrected Spearman / Kendall τ-b) because the
scores are tie-heavy by construction; the naive textbook formulas are wrong with
ties. Undefined metrics serialize as `null`, never `nan`.

**Expert ground truth.** `ExpertLabel` stores a domain expert's graded relevance
(1–5) plus `plausible` / `novel` / `trivial` flags per gap; several evaluators
can label the same gap and the service aggregates across them. The "relevant set"
for precision/recall is explicit and configurable (default: mean relevance ≥ 4
and not predominantly trivial).

```bash
# CLI: print the metrics table for a job
uv run python manage.py evaluate_job 7 --k 5 10

# REST: compute + persist a run
curl -XPOST http://localhost:8000/api/evaluation/run/ \
  -H 'Content-Type: application/json' \
  -d '{"gap_detection_job_id": 7}'

# REST: upsert expert labels (attributed to the authenticated user)
curl -XPOST http://localhost:8000/api/evaluation/labels/ \
  -H 'Content-Type: application/json' \
  -d '{"labels": [{"gap_id": 12, "relevance": 5, "is_plausible": true}]}'
```

## API

| Method | Path | Purpose |
|--------|------|---------|
| POST   | `/api/ingest/search/`                     | Synchronous multi-source query: normalize, dedupe, optionally persist (preview) |
| POST   | `/api/ingest/run/`                        | Create IngestionJob + dispatch async search/persist (202) |
| GET    | `/api/ingest/jobs/`                       | List IngestionJobs for a project (filter by `status`) |
| GET    | `/api/ingest/jobs/{id}/`                  | Full IngestionJob payload (status, stats, error) |
| POST   | `/api/mapping/run/`                       | Create MappingJob + dispatch async pipeline (202) |
| GET    | `/api/mapping/jobs/`                      | List MappingJobs (newest first, filter by status) |
| GET    | `/api/mapping/jobs/{id}/`                 | Full job payload (status, stats, error) |
| GET    | `/api/mapping/jobs/{id}/summary/`         | Consolidated summary: topics + top entities + co-occurrences |
| GET    | `/api/mapping/topics/`                    | Cluster list (optional `job_id`; defaults to latest success) |
| GET    | `/api/mapping/entities/`                  | Global entity ranking (filter by `type`) |
| GET    | `/api/mapping/cooccurrences/`             | Co-occurrence edges (optional `job_id`, `min_weight`) |
| POST   | `/api/gaps/run/`                          | Create GapDetectionJob from a successful MappingJob (202) |
| GET    | `/api/gaps/jobs/`                         | List GapDetectionJobs (filter by `status`, `mapping_job_id`) |
| GET    | `/api/gaps/jobs/{id}/`                    | Full GapDetectionJob payload (status, stats, error) |
| GET    | `/api/gaps/jobs/{id}/gaps/`               | Gaps for a job (sorted by rarity, filter by `type`) |
| GET    | `/api/gaps/jobs/{id}/report/`             | Auditable, evidence-grounded report: ranked opportunities + feasibility + confidence + evidence (optional `top_n`) |
| GET    | `/api/gaps/{id}/`                         | Single gap with full evidence rows |
| POST   | `/api/feasibility/assess/`                | Run sync feasibility assessment for a GapDetectionJob |
| GET    | `/api/feasibility/`                       | List assessments (filter by `gap_detection_job_id`, tiers) |
| GET    | `/api/feasibility/{gap_id}/`              | Single assessment for one gap |
| POST   | `/api/agents/runs/`                       | Start an orchestrated run (`gap_detection` / `feasibility` / `end_to_end`) (202) |
| GET    | `/api/agents/runs/`                       | List agent runs for a project (filter by `project_id`) |
| GET    | `/api/agents/runs/{id}/`                  | Run status, stats, `pending_review`, and operational `metrics` |
| POST   | `/api/agents/runs/{id}/resume/`           | Resume a run paused at a HITL node with a human decision (202) |
| POST   | `/api/evaluation/run/`                    | Compute + persist the evaluation metrics table for a GapDetectionJob |
| GET    | `/api/evaluation/runs/`                   | List evaluation runs for a job (`gap_detection_job_id`) |
| GET    | `/api/evaluation/runs/{id}/`              | Full stored metrics table for one evaluation run |
| POST   | `/api/evaluation/labels/`                 | Upsert expert labels for gaps (attributed to the caller) |
| GET    | `/api/evaluation/labels/`                 | List expert labels for a job (`gap_detection_job_id`) |
| GET    | `/api/docs/`                              | Swagger UI |
| GET    | `/api/redoc/`                             | ReDoc |
| GET    | `/api/schema/`                            | OpenAPI schema |

### Gap detection request / response

```bash
curl -XPOST http://localhost:8000/api/gaps/run/ \
  -H 'Content-Type: application/json' \
  -d '{"mapping_job_id": 4, "max_gaps": 50}'
```

```json
{ "job_id": 7, "status": "pending", "task_id": "..." }
```

Polling `/api/gaps/jobs/7/` returns the job with `status` transitioning `pending → running → success`. After success, `/api/gaps/jobs/7/gaps/` lists the candidate gaps and `/api/gaps/{id}/` returns the full evidence payload (title + DOI + quote per supporting document).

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

### Hybrid mode: infrastructure in Docker, app on host

The most convenient dev loop keeps only the stateful services in Docker (Postgres, Redis, Ollama — their ports are published on `localhost`) and runs Django + Celery directly on the host. Running as your own user also writes the sentence-transformers / Hugging Face cache under `~/.cache`, sidestepping the permission error the container hits when the read-only `/app` bind mount shadows its cache directory.

> **Note:** the project does **not** auto-load `.env` (no `python-dotenv`). Under Docker, compose injects it via `env_file:`; on the host the variables must come from your shell. The committed `.env` points at Docker hostnames (`db`, `redis`, `ollama`), which don't resolve on the host — override them with `localhost`.

1. Start only the infrastructure:

   ```bash
   docker compose up -d db redis ollama
   ```

2. Point the app at the published ports via a host-only `.env.local` (do not commit it):

   ```bash
   POSTGRES_DB=research_gap
   POSTGRES_USER=postgres
   POSTGRES_PASSWORD=postgres
   POSTGRES_HOST=localhost          # default is "db"; must be localhost on the host
   POSTGRES_PORT=5432
   CELERY_BROKER_URL=redis://localhost:6379/0
   CELERY_RESULT_BACKEND=redis://localhost:6379/0
   OLLAMA_BASE_URL=http://localhost:11434
   ```

   Load it into the current shell (`set -a` exports everything sourced):

   ```bash
   set -a; source .env.local; set +a
   ```

3. Migrate and run (this talks to the same Postgres the containers use):

   ```bash
   uv run python manage.py migrate
   uv run python manage.py runserver
   ```

4. In a second terminal (with `.env.local` loaded the same way), start the worker:

   ```bash
   uv run celery -A core worker -l INFO --pool=solo
   ```

Without `POSTGRES_DB` set, Django falls back to SQLite, and tasks can run in-process with `CELERY_TASK_ALWAYS_EAGER=1` (no Redis or worker needed). If host port 5432 is already taken, remap the published port in `docker-compose.yml` (e.g. `"55432:5432"`) and set `POSTGRES_PORT` to match.

Environment variables (all optional in dev):

- `DJANGO_SECRET_KEY`, `DJANGO_DEBUG`, `DJANGO_ALLOWED_HOSTS`
- `DJANGO_CORS_ALLOWED_ORIGINS` — comma-separated origins for the React dev server (defaults to `http://localhost:3000,http://127.0.0.1:3000`; requires `django-cors-headers`)
- `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_HOST`, `POSTGRES_PORT`
- `OPENALEX_MAILTO` — email for OpenAlex polite pool
- `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND` — default to `redis://localhost:6379/0`
- `CELERY_TASK_ALWAYS_EAGER=1` — run tasks in-process (test harness / no-Redis dev)
- `OLLAMA_BASE_URL` (default `http://ollama:11434`), `OLLAMA_MODEL` (default `llama3.2:3b`), `OLLAMA_TIMEOUT_SECONDS` (default `60`)
- `GITHUB_TOKEN` — optional token for GitHub repository search rate limits
- `HUGGINGFACE_TOKEN` — optional Hugging Face token for private dataset lookups
- `FEASIBILITY_LLM_MODEL`, `FEASIBILITY_PROMPT_VERSION` — optional feasibility-specific LLM overrides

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

Starts `app` (Gunicorn), `db` (Postgres 18), `redis` (7.4), `worker` (Celery), and `ollama` (LLM serving). All five are needed to exercise the gap-detection pipeline end-to-end; the mapping pipeline only needs the first four.

## Tests

```bash
uv run python manage.py test                # full suite
uv run python manage.py test ingestion      # ingestion only
uv run python manage.py test mapping        # mapping only
uv run python manage.py test gaps           # gaps only
uv run python manage.py test feasibility    # feasibility only
uv run python manage.py test evaluation     # evaluation harness only
```

Mapping, gap-detection, and feasibility tests mock the heavy collaborators — embedder/clusterer fakes for mapping, fake Ollama clients for LLM calls, and `httpx.MockTransport` for HTTP clients. Nothing in the suite needs Ollama, GitHub, Hugging Face, or a real ML model loaded.

## Roadmap

Ingestion, mapping, gap detection, feasibility assessment, the multi-agent orchestration layer (including the auditable explanation report and HITL review), and the evaluation harness (baselines, ablations, and ranking-correlation metrics against expert-labeled ground truth) are all in place. Remaining directions:

- Running the actual evaluation **study** on a bounded corpus with real expert labels (the harness is built; the case study itself is data collection, paper §VIII.C / §X)
- The `single_agent` single-prompt LLM baseline (currently a deferred strategy in the harness)
- Extraction/retrieval precision-recall against gold entities (paper §VIII.B names these as separate subtasks; the harness currently covers ranking and gap quality)
- Semantic deduplication on top of the existing dedup layers
- LLM token-cost accounting surfaced through the run metrics
