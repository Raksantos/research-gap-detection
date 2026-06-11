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

S2_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_FIELDS = "title,abstract,authors,year,externalIds,url,fieldsOfStudy,citationCount"
S2_MAX_PER_REQUEST = 100
# The relevance-search endpoint refuses paging past this offset.
S2_MAX_OFFSET = 1000


class SemanticScholarConnector(Connector):
    source_name = "semantic_scholar"

    def __init__(self, *, timeout: float = 20.0, api_key: str | None = None) -> None:
        super().__init__(timeout=timeout)
        # Optional: lifts the shared-pool rate limit when present.
        self.api_key = api_key or os.environ.get("S2_API_KEY")

    def fetch(self, query: str, limit: int) -> Iterable[dict[str, Any]]:
        remaining = max(0, limit)
        offset = 0
        while remaining > 0 and offset < S2_MAX_OFFSET:
            page_size = min(remaining, S2_MAX_PER_REQUEST, S2_MAX_OFFSET - offset)
            page = self._request_page(query, offset=offset, page_size=page_size)
            results = page.get("data") or []
            if not results:
                return
            for item in results[:remaining]:
                yield item
            remaining -= len(results)
            # `next` is the offset of the following page; absent when exhausted.
            next_offset = page.get("next")
            if next_offset is None:
                return
            offset = next_offset

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=0.5, max=8.0),
        reraise=True,
    )
    def _request_page(
        self, query: str, *, offset: int, page_size: int
    ) -> dict[str, Any]:
        params = {
            "query": query,
            "offset": offset,
            "limit": page_size,
            "fields": S2_FIELDS,
        }
        headers = {"x-api-key": self.api_key} if self.api_key else None
        with httpx.Client(timeout=self.timeout, headers=headers) as client:
            resp = client.get(S2_SEARCH_URL, params=params)
            resp.raise_for_status()
            return resp.json()

    def normalize(self, raw: dict[str, Any]) -> NormalizedDocument | None:
        external_id = raw.get("paperId")
        title = normalize_title(raw.get("title"))
        if not external_id or not title:
            return None

        authors = [clean_text(a.get("name")) for a in raw.get("authors") or []]
        authors = [a for a in authors if a]

        external_ids = raw.get("externalIds") or {}
        doi = normalize_doi(external_ids.get("DOI"))

        keywords = dedupe_preserve_order(
            [k for k in (clean_text(f) for f in raw.get("fieldsOfStudy") or []) if k]
        )

        return NormalizedDocument(
            source=self.source_name,
            external_id=external_id,
            title=title,
            abstract=clean_text(raw.get("abstract")),
            authors=authors,
            year=raw.get("year"),
            doi=doi,
            keywords=keywords,
            url=raw.get("url"),
            citation_count=raw.get("citationCount"),
        )
