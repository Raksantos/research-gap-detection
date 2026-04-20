from __future__ import annotations

from dataclasses import dataclass

from ingestion.normalization import NormalizedDocument

DEFAULT_MIN_ABSTRACT_LEN = 80


@dataclass(slots=True)
class DocumentFilter:
    year_min: int | None = None
    year_max: int | None = None
    min_abstract_len: int = DEFAULT_MIN_ABSTRACT_LEN
    require_abstract: bool = False

    def accepts(self, doc: NormalizedDocument) -> bool:
        if not doc.title:
            return False
        if self.year_min is not None and (doc.year is None or doc.year < self.year_min):
            return False
        if self.year_max is not None and (doc.year is None or doc.year > self.year_max):
            return False
        abstract_len = len(doc.abstract or "")
        if self.require_abstract and abstract_len == 0:
            return False
        if abstract_len and abstract_len < self.min_abstract_len:
            return False
        return True

    def apply(self, docs: list[NormalizedDocument]) -> list[NormalizedDocument]:
        return [d for d in docs if self.accepts(d)]
