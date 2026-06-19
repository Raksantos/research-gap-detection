# Contributing

Thanks for contributing to the Research Gap Detection **backend**.

## Development setup

```bash
uv sync
cp .env.example .env
POSTGRES_DB= uv run python manage.py migrate   # SQLite for local dev
make run                                        # http://localhost:8000
```

Run `make help` to see every target.

## Before opening a PR

- `make check` — ruff lint + the full test suite (coverage must stay **≥ 80%**).
- Add or update tests for any behavior change.
- If you changed a serializer or endpoint, run `make schema` and regenerate the
  frontend client; commit the result. The `schema-drift` CI job guards this.

## Conventions

- English docstrings (Google style: **Args / Returns / Raises**); no inline comments.
- Never hand-edit files under `*/migrations/` — use `make makemigrations`.
- New environment variables go in `.env.example`, documented.
- Keep the four-agent, Chain-of-Thought architecture intact (see `CLAUDE.md`).

## Pull requests

Use the PR template, keep changes focused, and make sure CI is green.
