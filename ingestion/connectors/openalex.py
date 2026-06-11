from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential_jitter

from ingestion.connectors.base import Connector
from ingestion.normalization import (
    NormalizedDocument,
    clean_text,
    dedupe_preserve_order,
    normalize_doi,
    normalize_title,
)

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
DEFAULT_PER_PAGE = 50
MAX_PER_PAGE = 200


class OpenAlexConnector(Connector):
    source_name = "openalex"

    def __init__(
        self,
        *,
        timeout: float = 20.0,
        mailto: str | None = None,
        concept_level_max: int = 2,
        concept_score_min: float = 0.3,
    ) -> None:
        super().__init__(timeout=timeout)
        self.mailto = mailto or os.environ.get("OPENALEX_MAILTO")
        self.concept_level_max = concept_level_max
        self.concept_score_min = concept_score_min

    def fetch(self, query: str, limit: int) -> Iterable[dict[str, Any]]:
        remaining = max(0, limit)
        cursor = "*"
        per_page = min(max(1, limit), MAX_PER_PAGE) if limit else DEFAULT_PER_PAGE
        while remaining > 0:
            page = self._request_page(query, per_page=per_page, cursor=cursor)
            results = page.get("results") or []
            if not results:
                return
            for item in results[:remaining]:
                yield item
            remaining -= len(results)
            cursor = (page.get("meta") or {}).get("next_cursor")
            if not cursor:
                return

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=0.5, max=8.0),
        reraise=True,
    )
    def _request_page(
        self, query: str, *, per_page: int, cursor: str
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "search": query,
            "per-page": per_page,
            "cursor": cursor,
        }
        if self.mailto:
            params["mailto"] = self.mailto
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(OPENALEX_WORKS_URL, params=params)
            resp.raise_for_status()
            return resp.json()

    def normalize(self, raw: dict[str, Any]) -> NormalizedDocument | None:
        external_id = raw.get("id")
        title = normalize_title(raw.get("title") or raw.get("display_name"))
        if not external_id or not title:
            return None

        authors = [
            clean_text((a.get("author") or {}).get("display_name"))
            for a in raw.get("authorships") or []
        ]
        authors = [a for a in authors if a]

        concepts = raw.get("concepts") or []
        keywords = [
            clean_text(c.get("display_name"))
            for c in concepts
            if (c.get("level") or 0) <= self.concept_level_max
            and (c.get("score") or 0.0) >= self.concept_score_min
        ]
        keywords = dedupe_preserve_order([k for k in keywords if k])

        return NormalizedDocument(
            source=self.source_name,
            external_id=external_id,
            title=title,
            abstract=_reconstruct_abstract(raw.get("abstract_inverted_index")),
            authors=authors,
            year=raw.get("publication_year"),
            doi=normalize_doi(raw.get("doi")),
            keywords=keywords,
            url=raw.get("id"),
            citation_count=raw.get("cited_by_count"),
        )


def _reconstruct_abstract(inverted: dict[str, list[int]] | None) -> str | None:
    if not inverted:
        return None
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted.items():
        for idx in idxs:
            positions.append((idx, word))
    if not positions:
        return None
    positions.sort(key=lambda p: p[0])
    return clean_text(" ".join(w for _, w in positions))
