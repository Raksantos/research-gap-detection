from __future__ import annotations

import threading
import time
from collections.abc import Iterable
from typing import Any

import feedparser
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

ARXIV_API_URL = 'https://export.arxiv.org/api/query'
ARXIV_MAX_PER_REQUEST = 100
ARXIV_MIN_INTERVAL_S = 3.0  # arXiv asks for ≥ 3s between requests


class ArxivConnector(Connector):
    source_name = 'arxiv'

    _last_request_at: float = 0.0
    _rate_limit_lock: threading.Lock = threading.Lock()

    def fetch(self, query: str, limit: int) -> Iterable[dict[str, Any]]:
        remaining = max(0, limit)
        start = 0
        while remaining > 0:
            page_size = min(remaining, ARXIV_MAX_PER_REQUEST)
            entries = self._request_page(query, start=start, page_size=page_size)
            if not entries:
                return
            for entry in entries[:remaining]:
                yield entry
            remaining -= len(entries)
            start += len(entries)
            if len(entries) < page_size:
                return

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1.0, max=10.0),
        reraise=True,
    )
    def _request_page(
        self, query: str, *, start: int, page_size: int
    ) -> list[dict[str, Any]]:
        self._respect_rate_limit()
        params = {
            'search_query': f'all:{query}',
            'start': start,
            'max_results': page_size,
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(ARXIV_API_URL, params=params)
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
        return list(parsed.entries or [])

    def _respect_rate_limit(self) -> None:
        # TODO: Replace with a shared (e.g. Redis-backed) limiter once the
        # ingestion runner scales beyond a single process.
        cls = type(self)
        with cls._rate_limit_lock:
            delta = time.monotonic() - cls._last_request_at
            if delta < ARXIV_MIN_INTERVAL_S:
                time.sleep(ARXIV_MIN_INTERVAL_S - delta)
            cls._last_request_at = time.monotonic()

    def normalize(self, raw: dict[str, Any]) -> NormalizedDocument | None:
        external_id = raw.get('id')
        title = normalize_title(raw.get('title'))
        if not external_id or not title:
            return None

        authors = [
            clean_text(a.get('name'))
            for a in raw.get('authors') or []
        ]
        authors = [a for a in authors if a]

        published = raw.get('published') or ''
        year: int | None = None
        if len(published) >= 4 and published[:4].isdigit():
            year = int(published[:4])

        tags = raw.get('tags') or []
        keywords = [clean_text(t.get('term')) for t in tags if t.get('term')]
        keywords = dedupe_preserve_order([k for k in keywords if k])

        doi = normalize_doi(raw.get('arxiv_doi') or raw.get('doi'))

        return NormalizedDocument(
            source=self.source_name,
            external_id=external_id,
            title=title,
            abstract=clean_text(raw.get('summary')),
            authors=authors,
            year=year,
            doi=doi,
            keywords=keywords,
            url=external_id,
        )
