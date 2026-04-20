from __future__ import annotations

import logging
import re
from collections.abc import Iterable

from django.db import transaction

from ingestion.models import Document
from mapping.models import DocumentEntity, Entity
from mapping.services.dictionaries import DEFAULT_DICTIONARIES, EntityDict
from mapping.services.embed import document_text

log = logging.getLogger(__name__)


class EntityMatcher:
    """Compile per-type dictionaries into a single case-insensitive regex."""

    def __init__(self, dictionaries: dict[str, EntityDict]) -> None:
        self._by_type: dict[str, re.Pattern[str]] = {}
        self._canonical: dict[str, dict[str, str]] = {}

        for entity_type, entries in dictionaries.items():
            pattern_to_canonical: dict[str, str] = {}
            alternatives: list[str] = []
            for canonical, patterns in entries.items():
                for pattern in patterns:
                    alt = re.escape(pattern)
                    alternatives.append(alt)
                    pattern_to_canonical[pattern.lower()] = canonical
            if not alternatives:
                continue
            alternatives.sort(key=len, reverse=True)
            regex = re.compile(
                r"(?<![A-Za-z0-9])(" + "|".join(alternatives) + r")(?![A-Za-z0-9])",
                re.IGNORECASE,
            )
            self._by_type[entity_type] = regex
            self._canonical[entity_type] = pattern_to_canonical

    def match(self, text: str) -> dict[str, set[str]]:
        """Return canonical names found in text, grouped by entity type."""
        results: dict[str, set[str]] = {}
        if not text:
            return results
        for entity_type, regex in self._by_type.items():
            found: set[str] = set()
            for m in regex.finditer(text):
                hit = m.group(0).lower()
                canonical = self._canonical[entity_type].get(hit)
                if canonical:
                    found.add(canonical)
            if found:
                results[entity_type] = found
        return results


def extract_entities(
    documents: Iterable[Document],
    matcher: EntityMatcher | None = None,
) -> dict[str, int]:
    """Populate Entity + DocumentEntity for each document.

    Returns counts of (new_entities, new_links) for observability.
    """
    matcher = matcher or EntityMatcher(DEFAULT_DICTIONARIES)
    new_entities = 0
    new_links = 0

    for doc in documents:
        text = document_text(doc)
        matches = matcher.match(text)
        if not matches:
            continue
        with transaction.atomic():
            for entity_type, canonicals in matches.items():
                for canonical in canonicals:
                    entity, created = Entity.objects.get_or_create(
                        type=entity_type,
                        normalized_name=canonical.lower(),
                        defaults={"name": canonical},
                    )
                    if created:
                        new_entities += 1
                    _, link_created = DocumentEntity.objects.get_or_create(
                        document=doc,
                        entity=entity,
                        defaults={"confidence": 1.0},
                    )
                    if link_created:
                        new_links += 1

    return {"new_entities": new_entities, "new_links": new_links}
