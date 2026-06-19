# Backend — Research Gap Detection

Django 6 + DRF + Celery (Redis broker) + LangGraph orchestration over a
provider-agnostic LiteLLM gateway (local Ollama by default). PostgreSQL/pgvector
in prod, SQLite in tests.
Managed with `uv`; formatted/linted with `ruff`.

The frontend is a separate repository (`research-gap-detection-front`), checked
out as a sibling. The two communicate over the OpenAPI contract: `make schema`
here writes `openapi/schema.json`, which the frontend turns into its typed client
via `yarn openapi:gen`.

## Apps (pipeline order)

1. `ingestion/` — fetch papers from arXiv, OpenAlex, Semantic Scholar, ACL
   Anthology; dedupe; persist into a project corpus.
2. `mapping/` — embeddings (sentence-transformers) + BERTopic clustering +
   dictionary-based entity extraction + entity co-occurrence graph.
3. `gaps/` — rarity of entity pairs + future-work/limitation phrase extraction +
   LLM classification → `Gap` + `GapEvidence`.
4. `feasibility/` — six-dimension scoring (dataset, benchmark, framework, cost,
   complexity, maturity) + an `is_attackable` verdict with reasoning.
5. `evaluation/` — metric/benchmark harness.
6. `agents/` — the multi-agent layer and LangGraph orchestration.
7. `accounts/`, `projects/` — auth (JWT) and project ownership.

## Multi-agent architecture (Chain-of-Thought)

All agents use **Chain-of-Thought**, not ReAct. Each LLM agent emits an ordered
`reasoning_steps` array before its answer, validated against a Pydantic schema in
`agents/schemas.py`. CoT is preferred over ReAct/Plan-and-Solve because the tasks
are single-pass, grounded extraction/judgement: transparent, cheap, cacheable,
schema-validatable. Branching tool work (resource lookups) is deterministic, not
an LLM control loop.

The four agents and where they run:

- **Researcher** (`agents/researcher.py`) — runs dataset/framework/benchmark
  availability checks deterministically; wired into `feasibility/services/pipeline.py`.
- **Writer** (`agents/writer.py`) — drafts gap summaries / feasibility justifications.
- **Reviewer** (`agents/reviewer.py`) — critiques drafts; approve/rewrite.
- **Prioritizer** (`agents/prioritizer.py`) — deterministic weighted ranking;
  wired into the `prioritize` graph node.

Prompts live in `agents/prompts.py`; guardrails (injection sanitization, schema
validation, refusal/grounding helpers, token caps) in `agents/guardrails.py`.

### Orchestration

LangGraph state machines in `agents/graphs/` over `OrchestrationState`. The
end-to-end graph:

`query_generation → ingestion → mapping → gap_detection → [HITL gap_approval] →
feasibility → prioritize → explanation`

`query_generation` powers theme-only autonomy: a run started with
`config={"theme": "..."}` derives the search query via `agents/query_planner.py`
(falls back to the theme verbatim). Driven by `agents/runner.py`; enqueued via
`agents/tasks.py:run_graph`; HTTP via `agents/views.py`.

### LLM gateway

`agents/llm.py:LLMGateway.chat_json(kind, system, user, schema=, max_tokens=)`,
built via `agents.llm.build_gateway`. Provider-agnostic through LiteLLM: set
`LLM_MODEL` to any LiteLLM id — `gpt-4o-mini`, `claude-3-5-haiku-latest`,
`gemini/gemini-1.5-flash`, or `openai/<name>` + `LLM_API_BASE` for a
self-hosted/local server. No default: `LLM_MODEL` must be set. Provider keys are
read from the environment. Gap-specific
prompts/parsing live in `gaps/services/llm_client.py` (`classify_abstract`,
`summarize_gap`). Responses are cached in `gaps.models.LLMResponseCache`, keyed
by model.

## Invariants

- The agent graph must **not** enqueue Celery sub-tasks: graph nodes call the
  inline `execute_*` functions in `mapping/tasks.py` / `gaps/tasks.py` directly.
- `execute_mapping_job` / `execute_gap_detection_job` are re-entrancy guarded
  (skip a job already `RUNNING`). `core/locks.py:project_lock` is a best-effort
  Redis lock acquired around agent runs (no-op without Redis).
- Never hand-edit `*/migrations/*`. Run `make makemigrations` after model changes.
- Config is read via `os.environ.get(...)`; see `.env.example` for all variables.

## Commands

- `make test` — pytest with coverage (≥80%); SQLite, `CELERY_TASK_ALWAYS_EAGER`.
- `make format` — `ruff format .`. Also run `uv run ruff check .` before committing.
- `make schema` — regenerate `openapi/schema.json` for the frontend client.
- `make infra` / `make run` / `make migrate`.

Run a subset: `uv run pytest --ds=core.settings -q agents/tests`.
