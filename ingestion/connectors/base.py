from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any

from ingestion.normalization import NormalizedDocument


class Connector(ABC):
    """Abstract base for corpus source connectors.

    A connector is responsible for talking to one external source (OpenAlex,
    arXiv, ...), fetching raw records for a query, and turning them into
    `NormalizedDocument` instances. It does not persist and does not dedupe;
    those are orchestration concerns handled one layer up.
    """

    source_name: str

    def __init__(self, *, timeout: float = 20.0) -> None:
        self.timeout = timeout

    @abstractmethod
    def fetch(self, query: str, limit: int) -> Iterable[dict[str, Any]]:
        """Yield raw records from the source API."""

    @abstractmethod
    def normalize(self, raw: dict[str, Any]) -> NormalizedDocument | None:
        """Turn a raw record into a NormalizedDocument, or None if unusable."""

    def search(self, query: str, limit: int) -> list[NormalizedDocument]:
        out: list[NormalizedDocument] = []
        for raw in self.fetch(query, limit):
            doc = self.normalize(raw)
            if doc is not None:
                out.append(doc)
        return out
