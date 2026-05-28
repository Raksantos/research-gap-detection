from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any

from agents.models import AgentMemory

DEFAULT_TOP_K = int(os.environ.get("AGENT_MEMORY_TOP_K", "5"))

_embedder: Any | None = None


def _get_embedder() -> Any:
    global _embedder
    if _embedder is None:
        from mapping.services.embed import SentenceTransformerEmbedder

        _embedder = SentenceTransformerEmbedder()
    return _embedder


def _embed(text: str, embedder: Any | None) -> Sequence[float]:
    return (embedder or _get_embedder()).encode([text])[0]


def upsert(
    scope: str,
    content: str,
    *,
    project_id: int | None = None,
    metadata: dict | None = None,
    embedder: Any | None = None,
) -> AgentMemory:
    """Embed and store one memory under a scope (and optionally a project)."""
    return AgentMemory.objects.create(
        scope=scope,
        content=content,
        project_id=project_id,
        embedding=list(_embed(content, embedder)),
        metadata=metadata or {},
    )


def recall(
    scope: str,
    query: str,
    *,
    project_id: int | None = None,
    top_k: int | None = None,
    embedder: Any | None = None,
) -> list[str]:
    """Return the contents of the top-k memories most similar to `query`.

    Uses pgvector cosine distance, so this runs against Postgres only.
    """
    from pgvector.django import CosineDistance

    vector = list(_embed(query, embedder))
    qs = AgentMemory.objects.filter(scope=scope)
    if project_id is not None:
        qs = qs.filter(project_id=project_id)
    qs = qs.order_by(CosineDistance("embedding", vector))[: (top_k or DEFAULT_TOP_K)]
    return [m.content for m in qs]


def make_recaller(
    scope: str, *, project_id: int | None = None, top_k: int | None = None
) -> Callable[[str], list[str]]:
    """Build a ``query -> [content]`` callable for an agent's memory_recall hook."""

    def _recall(query: str) -> list[str]:
        return recall(scope, query, project_id=project_id, top_k=top_k)

    return _recall
