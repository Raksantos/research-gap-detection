from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import Protocol

from django.db import transaction

from ingestion.models import Document
from mapping.models import DocumentEmbedding

log = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_BATCH_SIZE = 32


class Embedder(Protocol):
    model_name: str

    def encode(self, texts: Sequence[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(
            list(texts), convert_to_numpy=True, show_progress_bar=False
        )
        return vectors.tolist()


def document_text(doc: Document) -> str:
    parts = [doc.title or "", doc.abstract or ""]
    return "\n\n".join(p for p in parts if p).strip()


def embed_documents(
    documents: Iterable[Document],
    embedder: Embedder,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    batch: list[Document] = []
    total = 0
    for doc in documents:
        batch.append(doc)
        if len(batch) >= batch_size:
            total += _flush_batch(batch, embedder)
            batch.clear()
    if batch:
        total += _flush_batch(batch, embedder)
    return total


def _flush_batch(docs: list[Document], embedder: Embedder) -> int:
    texts = [document_text(d) for d in docs]
    vectors = embedder.encode(texts)
    if len(vectors) != len(docs):
        raise RuntimeError(
            f"embedder returned {len(vectors)} vectors for {len(docs)} documents"
        )
    with transaction.atomic():
        for doc, vector in zip(docs, vectors, strict=True):
            DocumentEmbedding.objects.update_or_create(
                document=doc,
                defaults={
                    "model_name": embedder.model_name,
                    "dim": len(vector),
                    "vector": list(vector),
                },
            )
    return len(docs)
