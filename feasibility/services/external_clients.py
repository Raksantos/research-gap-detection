from __future__ import annotations

import hashlib
import logging
import os
from typing import Any

import httpx
from django.utils import timezone
from tenacity import retry, stop_after_attempt, wait_exponential

from feasibility.models import ExternalLookupCache


log = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 10.0


class ExternalLookupError(RuntimeError):
    pass


def _cache_key(provider: str, query: str) -> str:
    normalized = " ".join(query.lower().split())
    h = hashlib.sha256()
    h.update(provider.encode("utf-8"))
    h.update(b"\x00")
    h.update(normalized.encode("utf-8"))
    return h.hexdigest()


class _BaseExternalClient:
    provider = ""

    def __init__(
        self,
        *,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    def _http(self) -> httpx.Client:
        return httpx.Client(timeout=self.timeout_seconds, transport=self._transport)

    def _cached_response(self, query: str) -> list[dict[str, Any]] | None:
        entry = ExternalLookupCache.objects.filter(
            key=_cache_key(self.provider, query)
        ).first()
        if entry is None:
            return None
        response = entry.response
        return response if isinstance(response, list) else []

    def _save_response(
        self, query: str, response: list[dict[str, Any]], status_code: int
    ) -> None:
        ExternalLookupCache.objects.update_or_create(
            key=_cache_key(self.provider, query),
            defaults={
                "provider": self.provider,
                "query": query,
                "response": response,
                "status_code": status_code,
                "created_at": timezone.now(),
            },
        )


class HuggingFaceClient(_BaseExternalClient):
    provider = "huggingface"

    def search_datasets(
        self, query: str, *, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        if not force_refresh:
            cached = self._cached_response(query)
            if cached is not None:
                return cached
        try:
            payload, status_code = self._search(query)
        except Exception as exc:
            log.warning("Hugging Face lookup failed for %r: %s", query, exc)
            raise ExternalLookupError(str(exc)) from exc
        self._save_response(query, payload, status_code)
        return payload

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        reraise=True,
    )
    def _search(self, query: str) -> tuple[list[dict[str, Any]], int]:
        headers = {}
        token = os.environ.get("HUGGINGFACE_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        with self._http() as client:
            resp = client.get(
                "https://huggingface.co/api/datasets",
                params={"search": query, "limit": 10},
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()
        items = []
        for item in data if isinstance(data, list) else []:
            dataset_id = item.get("id") or item.get("name")
            if not dataset_id:
                continue
            items.append(
                {
                    "name": dataset_id,
                    "source": "huggingface",
                    "url": f"https://huggingface.co/datasets/{dataset_id}",
                }
            )
        return items, resp.status_code


class GitHubClient(_BaseExternalClient):
    provider = "github"

    def search_repos(
        self, query: str, *, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        if not force_refresh:
            cached = self._cached_response(query)
            if cached is not None:
                return cached
        try:
            payload, status_code = self._search(query)
        except Exception as exc:
            log.warning("GitHub lookup failed for %r: %s", query, exc)
            raise ExternalLookupError(str(exc)) from exc
        self._save_response(query, payload, status_code)
        return payload

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        reraise=True,
    )
    def _search(self, query: str) -> tuple[list[dict[str, Any]], int]:
        headers = {"Accept": "application/vnd.github+json"}
        token = os.environ.get("GITHUB_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        q = f"{query} language:Python stars:>100"
        with self._http() as client:
            resp = client.get(
                "https://api.github.com/search/repositories",
                params={"q": q, "sort": "stars", "order": "desc", "per_page": 10},
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()
        items = []
        for item in data.get("items", []) if isinstance(data, dict) else []:
            name = item.get("full_name") or item.get("name")
            if not name:
                continue
            items.append(
                {
                    "name": name,
                    "url": item.get("html_url", ""),
                    "stars": int(item.get("stargazers_count") or 0),
                    "source": "github",
                }
            )
        return items, resp.status_code
