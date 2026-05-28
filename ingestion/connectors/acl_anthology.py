from __future__ import annotations

import threading
from collections.abc import Iterable
from typing import Any

from ingestion.connectors.base import Connector
from ingestion.normalization import (
    NormalizedDocument,
    clean_text,
    dedupe_preserve_order,
    normalize_doi,
    normalize_title,
)

# Process-level cache of the loaded Anthology. The first load clones the
# ACL Anthology data repo (heavy), so we pay it once and reuse across requests.
_anthology_lock = threading.Lock()
_anthology: Any | None = None


def _load_anthology() -> Any:
    global _anthology
    with _anthology_lock:
        if _anthology is None:
            from acl_anthology import Anthology

            anth = Anthology.from_repo()
            anth.load_all()
            _anthology = anth
        return _anthology


def _plain_text(value: Any) -> str | None:
    """ACL `MarkupText` → plain string; pass through plain strings/None."""
    if value is None:
        return None
    as_text = getattr(value, "as_text", None)
    return as_text() if callable(as_text) else str(value)


class AclAnthologyConnector(Connector):
    """ACL Anthology source via the official `acl-anthology` package.

    The Anthology has no live search API, so this connector loads the full
    corpus once (lazily, process-cached) and runs an in-memory keyword match
    over title + abstract. It is opt-in (not in `DEFAULT_SOURCES`) because the
    first load downloads the Anthology data.
    """

    source_name = "acl_anthology"

    def __init__(self, *, timeout: float = 20.0, anthology: Any | None = None) -> None:
        super().__init__(timeout=timeout)
        # Injectable for tests so they never touch the network/data clone.
        self._anthology = anthology

    def _papers(self) -> Iterable[Any]:
        anth = self._anthology if self._anthology is not None else _load_anthology()
        return anth.papers()

    def fetch(self, query: str, limit: int) -> Iterable[Any]:
        terms = [t for t in query.lower().split() if t]
        remaining = max(0, limit)
        for paper in self._papers():
            if remaining <= 0:
                return
            if all(term in self._haystack(paper) for term in terms):
                yield paper
                remaining -= 1

    @staticmethod
    def _haystack(paper: Any) -> str:
        title = _plain_text(getattr(paper, "title", None)) or ""
        abstract = _plain_text(getattr(paper, "abstract", None)) or ""
        return f"{title}\n{abstract}".lower()

    def normalize(self, raw: Any) -> NormalizedDocument | None:
        external_id = getattr(raw, "full_id", None)
        title = normalize_title(_plain_text(getattr(raw, "title", None)))
        if not external_id or not title:
            return None

        authors: list[str] = []
        for spec in getattr(raw, "authors", None) or []:
            name = getattr(spec, "name", None)
            full = clean_text(name.as_full() if name is not None else None)
            if full:
                authors.append(full)

        year_raw = getattr(raw, "year", None)
        year = int(year_raw) if year_raw and str(year_raw).isdigit() else None

        keywords = dedupe_preserve_order(
            [k for k in (getattr(raw, "venue_ids", None) or []) if k]
        )

        return NormalizedDocument(
            source=self.source_name,
            external_id=str(external_id),
            title=title,
            abstract=clean_text(_plain_text(getattr(raw, "abstract", None))),
            authors=authors,
            year=year,
            doi=normalize_doi(getattr(raw, "doi", None)),
            keywords=keywords,
            url=getattr(raw, "web_url", None),
        )
