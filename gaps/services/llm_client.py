from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, NamedTuple

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from gaps.models import LLMResponseCache


log = logging.getLogger(__name__)


PROMPT_VERSION = "gaps-v1"
DEFAULT_BASE_URL = "http://ollama:11434"
DEFAULT_MODEL = "llama3.2:3b"
DEFAULT_TIMEOUT_SECONDS = 60.0


_CLASSIFY_SYSTEM = """You are a research-gap classifier. Given a paper abstract, output JSON:
{
  "has_implicit_gap": bool,
  "gap_phrases": [
    {"phrase_type": "future_work|limitation|underexplored|remains_unclear",
     "quote": "<exact span from abstract>",
     "confidence": 0..1}
  ],
  "candidate_gap_topics": ["<short noun phrase>", ...]
}
Only emit phrases actually present in the text. If no gap signal, return has_implicit_gap=false and empty arrays."""


_SUMMARIZE_SYSTEM = """You are a research-gap explainer. Given two entities and a few abstract excerpts that hint at a gap between them, output JSON:
{
  "summary": "<one-sentence statement of the gap>",
  "rationale": "<2-3 sentences explaining why this is a gap and what evidence supports it>"
}
Be concrete: name the entities and the kind of gap. Do not invent facts."""


class ClassificationResult(NamedTuple):
    has_implicit_gap: bool
    gap_phrases: list[dict[str, Any]]
    candidate_gap_topics: list[str]
    raw: dict[str, Any]
    cached: bool


class GapSummary(NamedTuple):
    summary: str
    rationale: str
    raw: dict[str, Any]
    cached: bool


class OllamaClient:
    """Thin client for the Ollama /api/chat endpoint with JSON-mode + cache.

    Cache lookups happen before any network call. Network failures retry up to
    3 times with exponential backoff; after exhaustion, the error propagates so
    the pipeline can mark the job as failed.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        prompt_version: str = PROMPT_VERSION,
        transport: httpx.BaseTransport | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.prompt_version = prompt_version
        self._transport = transport
        # Sent on every request — lets an authenticated Ollama proxy (e.g. the
        # lab's X-API-Key gateway) work without changing the chat protocol.
        self._headers = headers or {}

    def _http(self) -> httpx.Client:
        return httpx.Client(
            timeout=self.timeout_seconds,
            transport=self._transport,
            headers=self._headers,
        )

    def _cache_key(self, kind: str, payload: str) -> str:
        h = hashlib.sha256()
        for part in (self.model, self.prompt_version, kind, payload):
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()

    def _get_cached(self, key: str) -> dict[str, Any] | None:
        entry = LLMResponseCache.objects.filter(key=key).first()
        return entry.response if entry else None

    def _save_cache(self, key: str, response: dict[str, Any]) -> None:
        LLMResponseCache.objects.update_or_create(
            key=key,
            defaults={
                "prompt_version": self.prompt_version,
                "response": response,
            },
        )

    def chat_json(
        self,
        *,
        kind: str,
        system: str,
        user: str,
        force_refresh: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        """Run a JSON-mode chat prompt with the same cache contract.

        Returns ``(parsed_response, cached)``. The feasibility pipeline uses
        this for prompts that are not abstract classification or gap summaries.
        """
        payload = f"{system}\n\n{user}"
        key = self._cache_key(kind, payload)
        if not force_refresh:
            cached = self._get_cached(key)
            if cached is not None:
                return cached, True
        parsed = self._chat(system, user)
        self._save_cache(key, parsed)
        return parsed, False

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def _chat(self, system: str, user: str) -> dict[str, Any]:
        with self._http() as client:
            resp = client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "format": "json",
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
            )
            resp.raise_for_status()
            data = resp.json()
            content = data.get("message", {}).get("content", "")
            try:
                return json.loads(content)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Ollama returned non-JSON content: {content[:200]!r}"
                ) from exc

    def classify_abstract(
        self, title: str, abstract: str
    ) -> ClassificationResult:
        payload = f"{title}\n{abstract}"
        key = self._cache_key("classify", payload)
        cached = self._get_cached(key)
        if cached is not None:
            return ClassificationResult(
                has_implicit_gap=bool(cached.get("has_implicit_gap", False)),
                gap_phrases=cached.get("gap_phrases", []),
                candidate_gap_topics=cached.get("candidate_gap_topics", []),
                raw=cached,
                cached=True,
            )
        user = f"Title: {title}\n\nAbstract:\n{abstract}"
        parsed = self._chat(_CLASSIFY_SYSTEM, user)
        self._save_cache(key, parsed)
        return ClassificationResult(
            has_implicit_gap=bool(parsed.get("has_implicit_gap", False)),
            gap_phrases=parsed.get("gap_phrases", []),
            candidate_gap_topics=parsed.get("candidate_gap_topics", []),
            raw=parsed,
            cached=False,
        )

    def summarize_gap(
        self,
        entity_a_name: str,
        entity_b_name: str,
        evidence_quotes: list[str],
    ) -> GapSummary:
        quotes_block = "\n".join(f"- {q}" for q in evidence_quotes)
        payload = f"{entity_a_name}|{entity_b_name}|{quotes_block}"
        key = self._cache_key("summarize", payload)
        cached = self._get_cached(key)
        if cached is not None:
            return GapSummary(
                summary=cached.get("summary", ""),
                rationale=cached.get("rationale", ""),
                raw=cached,
                cached=True,
            )
        user = (
            f"Entity A: {entity_a_name}\n"
            f"Entity B: {entity_b_name}\n\n"
            f"Evidence excerpts from abstracts:\n{quotes_block}"
        )
        parsed = self._chat(_SUMMARIZE_SYSTEM, user)
        self._save_cache(key, parsed)
        return GapSummary(
            summary=parsed.get("summary", ""),
            rationale=parsed.get("rationale", ""),
            raw=parsed,
            cached=False,
        )
