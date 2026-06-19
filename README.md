<div align="center">

# 🔭 Research Gap Detection — Backend

**An autonomous multi-agent system that mines scientific literature to surface, explain, and prioritize under-explored research gaps.**

Enter a research _theme_ → the agents plan a search, ingest papers, map the field, detect gaps, judge feasibility, and rank what's worth doing next — end to end.

<br/>

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Django](https://img.shields.io/badge/Django-6-092E20?logo=django&logoColor=white)
![DRF](https://img.shields.io/badge/DRF-3.17-A30000)
![Celery](https://img.shields.io/badge/Celery-5.6-37814A?logo=celery&logoColor=white)
![Postgres](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-orchestration-1C3C3C)
![LLM](https://img.shields.io/badge/LLM-LiteLLM%20(any%20provider)-000000)

![Tests](https://img.shields.io/badge/tests-329%20passing-success?logo=pytest&logoColor=white)
![Coverage](https://img.shields.io/badge/coverage-93%25-success)
![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)
![uv](https://img.shields.io/badge/packaging-uv-DE5FE9)
![License](https://img.shields.io/badge/license-MIT-blue)

[Overview](#-overview) · [Features](#-features) · [Architecture](#-architecture) · [Quick start](#-quick-start) · [Usage](#-usage) · [API](#-api-reference) · [Testing](#-testing) · [Roadmap](#-roadmap) · [Contributing](#-contributing)

</div>

---

## 📖 Overview

Research Gap Detection turns a free-text **theme** into a ranked, evidence-backed list of research opportunities. A LangGraph state machine drives four specialized **Chain-of-Thought agents** over a six-stage pipeline; every recommendation is traceable back to the corpus quotes that justify it.

The frontend lives in the sibling repository **[`research-gap-detection-front`](../research-gap-detection-front)** and talks to this API over a generated OpenAPI contract.

## ✨ Features

- 🧠 **Four Chain-of-Thought agents** — Researcher, Writer, Reviewer, Prioritizer — with auditable `reasoning_steps` (no ReAct; deterministic, cacheable, schema-validated).
- 🎯 **Theme-only autonomy** — supply just a theme; a query-planner derives the search, then the graph runs ingestion → mapping → gaps → feasibility → ranking.
- 📚 **Multi-source ingestion** — OpenAlex, arXiv, Semantic Scholar, ACL Anthology with normalization and three-layer dedup (DOI → title → fuzzy).
- 🗺️ **Knowledge mapping** — sentence-transformer embeddings + BERTopic clustering + dictionary entity extraction + co-occurrence graph (clean, stop-word-filtered topic labels).
- 🔍 **Gap detection** — rarity over the co-occurrence graph + future-work/limitation mining from abstracts **and parsed PDF Conclusions** + LLM classification.
- ⚖️ **Feasibility + attackability** — six-dimension scoring with an explicit `is_attackable` verdict and grounded reasoning.
- 🛡️ **Guardrails** — prompt-injection sanitization, Pydantic output validation, token caps, grounding checks.
- 🧑‍⚖️ **Human-in-the-loop** — the graph can pause for gap approval and resume from a Postgres checkpoint.
- 🔌 **Provider-agnostic LLM** — any provider via LiteLLM (OpenAI, Anthropic, Gemini, or a self-hosted/local server); set `LLM_MODEL` (+ key or `LLM_API_BASE`) in `.env`. Responses cached by content hash.

## 🏗️ Architecture

The end-to-end orchestration graph (LangGraph):

```mermaid
flowchart LR
    T([Theme]) --> QG[query_generation]
    QG --> I[ingestion]
    I --> M[mapping]
    M --> G[gap_detection]
    G --> H{gap_approval\nHITL}
    H -->|approved| F[feasibility]
    F --> P[prioritize]
    P --> E[explanation]
    E --> R([Ranked, evidence-backed gaps])
```

| Stage | App | What it does |
|------|-----|--------------|
| Query planning | `agents` | Theme → search query + sources (CoT `QueryPlannerAgent`). |
| Ingestion | `ingestion` | Fetch, normalize, dedupe, persist the corpus. |
| Mapping | `mapping` | Embed → BERTopic clusters → entities → co-occurrence graph. |
| Gap detection | `gaps` | Rarity + phrase/Conclusion mining + LLM classify → `Gap` + evidence. |
| Feasibility | `feasibility` | 6-dimension scores + `is_attackable` verdict + reasoning (**Researcher** agent). |
| Drafting | `agents` | **Writer** drafts the gap summary; **Reviewer** critiques/rewrites. |
| Prioritize | `agents` | **Prioritizer** ranks by feasibility, rarity, support. |
| Explanation | `gaps` | Auditable report: opportunities + confidence + corpus evidence. |

**Stack:** Python 3.14 · Django 6 + DRF · Celery 5.6 + Redis · LangGraph + LiteLLM · PostgreSQL 18 / pgvector · BERTopic + sentence-transformers · PyMuPDF · `uv` · `ruff`.

## 🚀 Quick start

### Option A — one command (Docker)

Set `LLM_MODEL` + the provider key (e.g. `OPENAI_API_KEY`) in `.env`, then:

```bash
docker compose up --build          # app + worker + Postgres + Redis (remote LLM)
```

Prefer a local model? Start the optional Ollama service and point the gateway at it:

```bash
docker compose --profile local-llm up --build
docker compose exec ollama ollama pull llama3.2:3b   # pull the model once
# in .env: LLM_MODEL=openai/llama3.2:3b  +  LLM_API_BASE=http://ollama:11434/v1
```

### Option B — local (SQLite, no external services)

```bash
uv sync                                              # install deps (Python 3.14)
cp .env.example .env                                 # then edit as needed
POSTGRES_DB= uv run python manage.py migrate         # SQLite fallback
POSTGRES_DB= uv run python manage.py seed_demo       # demo project + data
make run                                             # http://localhost:8000
```

- API docs: `http://localhost:8000/api/docs/` (Swagger) · `/api/redoc/` · `/api/schema/`
- See **[`DEPLOYMENT.md`](DEPLOYMENT.md)** for production notes and troubleshooting.

## 🔧 Usage

Start a fully autonomous run from a theme:

```bash
curl -XPOST http://localhost:8000/api/agents/runs/ \
  -H 'Content-Type: application/json' \
  -d '{"graph": "end_to_end", "project_id": 1,
       "config": {"theme": "reinforcement learning for drug discovery"}}'
```

Or drive a single stage (e.g. gap detection over an existing map):

```bash
curl -XPOST http://localhost:8000/api/gaps/run/ \
  -H 'Content-Type: application/json' \
  -d '{"mapping_job_id": 4, "max_gaps": 50}'
```

Poll the run/job, then read the auditable report at `GET /api/gaps/jobs/{id}/report/`.

## 📡 API reference

<details>
<summary><b>Endpoints</b> (click to expand)</summary>

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/api/ingest/search/` | Synchronous multi-source query (preview/persist) |
| POST | `/api/ingest/run/` | Create IngestionJob + async search/persist |
| GET | `/api/ingest/jobs/` · `/api/ingest/jobs/{id}/` | List / detail ingestion jobs |
| POST | `/api/mapping/run/` | Create MappingJob + async pipeline |
| GET | `/api/mapping/jobs/` · `/{id}/` · `/{id}/summary/` | Jobs, detail, consolidated summary |
| GET | `/api/mapping/topics/` · `/entities/` · `/cooccurrences/` | Clusters, entity ranking, edges |
| POST | `/api/gaps/run/` | Create GapDetectionJob from a successful MappingJob |
| GET | `/api/gaps/jobs/` · `/{id}/` · `/{id}/gaps/` | Jobs, detail, gaps list |
| GET | `/api/gaps/jobs/{id}/report/` | Auditable, evidence-grounded report |
| GET | `/api/gaps/{id}/` | Single gap with full evidence |
| POST | `/api/feasibility/assess/` | Run feasibility assessment for a job |
| GET | `/api/feasibility/` · `/{gap_id}/` | List / detail assessments (with attackability) |
| POST | `/api/agents/runs/` | Start an orchestrated run (`gap_detection`/`feasibility`/`end_to_end`) |
| GET | `/api/agents/runs/` · `/{id}/` | List runs · run status, stats, per-agent metrics |
| POST | `/api/agents/runs/{id}/resume/` | Resume a HITL-paused run with a decision |
| POST | `/api/evaluation/run/` · GET `/runs/` · `/{id}/` | Compute / list / detail evaluation metrics |
| POST | `/api/evaluation/labels/` · GET `/labels/` | Upsert / list expert relevance labels |
| GET | `/api/docs/` · `/api/redoc/` · `/api/schema/` | Swagger · ReDoc · OpenAPI schema |

</details>

After changing any serializer/endpoint, regenerate the contract with `make schema` and the frontend client with `yarn openapi:gen` (CI guards drift).

## 🧪 Testing

```bash
make test       # full pytest suite on SQLite, coverage gate >= 80%
make lint       # ruff check
make format     # ruff format
make check      # lint + test
```

Heavy collaborators are faked (embedder/clusterer, the LLM gateway, `httpx.MockTransport`) — no GPU, network, or real model needed. **329 tests, ~93% coverage.**

## 📁 Project structure

```
core/          Django project (settings, urls, celery, locks)
ingestion/     Connectors (OpenAlex/arXiv/S2/ACL), dedup, fulltext (PDF), services
mapping/       embed · cluster (text_utils) · extract · graph · pipeline · seed_demo
gaps/          rarity · phrase_extraction · llm_client · pipeline · report
feasibility/   dataset/benchmark/framework checks · estimators · attackability · pipeline
agents/        prompts · schemas · guardrails · llm gateway · query_planner ·
               researcher · writer · reviewer · prioritizer · graphs/ · runner
evaluation/    metrics · strategies · services (baselines, ablations, ranking quality)
```

## 🗺️ Roadmap

- [x] Multi-source ingestion + dedup
- [x] Knowledge mapping (clusters, entities, co-occurrence) with clean labels
- [x] Gap detection (rarity + phrase/Conclusion mining + LLM)
- [x] Feasibility scoring + `is_attackable` verdict & reasoning
- [x] Uniform Chain-of-Thought agents + guardrails
- [x] Theme-only end-to-end autonomy + HITL
- [x] Real PDF full-text / Conclusion parsing
- [x] Evaluation harness (baselines, ablations, ranking metrics)
- [ ] Run the evaluation **study** on a labeled corpus
- [ ] `single_agent` single-prompt baseline (currently deferred)
- [ ] Semantic deduplication layer
- [ ] LLM token-cost accounting in run metrics

## 🤝 Contributing

1. Create a branch and run `uv sync`.
2. Keep it green: `make check` (ruff + tests, coverage ≥ 80%). New behavior needs tests.
3. After contract changes: `make schema`, then regenerate the frontend client.
4. Conventions: English docstrings (Args/Returns/Raises), no inline comments, no hand-edited migrations.
5. Open a PR using the template in `.github/pull_request_template.md`.

## 👥 Authors

- Bruna Falcucci
- Bruno Lemos
- Rodrigo Santos

## 📄 License

Distributed under the **MIT License** — see [`LICENSE`](LICENSE).
