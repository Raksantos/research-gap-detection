from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field

from django.db import transaction

from ingestion.connectors.acl_anthology import AclAnthologyConnector
from ingestion.connectors.arxiv import ArxivConnector
from ingestion.connectors.base import Connector
from ingestion.connectors.openalex import OpenAlexConnector
from ingestion.connectors.semantic_scholar import SemanticScholarConnector
from ingestion.dedup import deduplicate
from ingestion.filters import DocumentFilter
from ingestion.models import Document, IngestionJob, ProjectDocument
from ingestion.normalization import NormalizedDocument
from projects.models import Project

log = logging.getLogger(__name__)

CONNECTOR_REGISTRY: dict[str, type[Connector]] = {
    OpenAlexConnector.source_name: OpenAlexConnector,
    ArxivConnector.source_name: ArxivConnector,
    SemanticScholarConnector.source_name: SemanticScholarConnector,
    AclAnthologyConnector.source_name: AclAnthologyConnector,
}

# Every selectable source (used for request validation choices).
ALL_SOURCES = list(CONNECTOR_REGISTRY)

# Sources queried when the caller doesn't specify any. ACL Anthology is opt-in
# (its first load downloads the Anthology corpus), so it's excluded here but
# remains selectable via ALL_SOURCES.
DEFAULT_SOURCES = [
    name for name in ALL_SOURCES if name != AclAnthologyConnector.source_name
]
DEFAULT_LIMIT = 50
MAX_LIMIT = 200


@dataclass(slots=True)
class SearchRequest:
    query: str
    project: Project
    sources: list[str] = field(default_factory=lambda: DEFAULT_SOURCES.copy())
    limit: int = DEFAULT_LIMIT
    dedupe: bool = True
    persist: bool = True
    doc_filter: DocumentFilter = field(default_factory=DocumentFilter)


@dataclass(slots=True)
class SearchResult:
    documents: list[NormalizedDocument]
    per_source_counts: dict[str, int]
    filtered_out: int
    duplicates_collapsed: int
    persisted: int


def run_search(req: SearchRequest, *, job: IngestionJob | None = None) -> SearchResult:
    limit = max(1, min(req.limit, MAX_LIMIT))
    per_source: dict[str, int] = {}
    collected: list[NormalizedDocument] = []

    for name in req.sources:
        connector_cls = CONNECTOR_REGISTRY.get(name)
        if connector_cls is None:
            log.warning("unknown source %r, skipping", name)
            continue
        try:
            docs = connector_cls().search(req.query, limit)
        except Exception:
            log.exception("connector %s failed for query=%r", name, req.query)
            per_source[name] = 0
            continue
        per_source[name] = len(docs)
        collected.extend(docs)

    pre_filter = len(collected)
    collected = req.doc_filter.apply(collected)
    filtered_out = pre_filter - len(collected)

    pre_dedup = len(collected)
    if req.dedupe:
        collected = deduplicate(collected)
    duplicates_collapsed = pre_dedup - len(collected)

    persisted = _persist(collected, req.project, job) if req.persist else 0

    return SearchResult(
        documents=collected,
        per_source_counts=per_source,
        filtered_out=filtered_out,
        duplicates_collapsed=duplicates_collapsed,
        persisted=persisted,
    )


@transaction.atomic
def _persist(
    docs: list[NormalizedDocument],
    project: Project,
    job: IngestionJob | None = None,
) -> int:
    count = 0
    for doc in docs:
        defaults = asdict(doc)
        defaults.pop("source")
        defaults.pop("external_id")
        update_defaults = {**defaults, "abstract": doc.abstract or ""}
        # Don't let a source that omits citations (arXiv, ACL) clobber a count an
        # earlier source already recorded for the same work; only write it when
        # this source actually reported one.
        if doc.citation_count is None:
            update_defaults.pop("citation_count", None)
        obj, created = Document.objects.update_or_create(
            source=doc.source,
            external_id=doc.external_id,
            defaults=update_defaults,
            create_defaults={**update_defaults, "sources": [doc.source]},
        )
        if not created and doc.source not in (obj.sources or []):
            obj.sources = list(dict.fromkeys([*(obj.sources or []), doc.source]))
            obj.save(update_fields=["sources"])
        # Add the document to the project's corpus. The unique (project,
        # document) constraint makes a re-search of the same project a no-op;
        # the first job to pull in a document keeps the added_via_job link.
        ProjectDocument.objects.get_or_create(
            project=project,
            document=obj,
            defaults={"added_via_job": job},
        )
        count += 1
    return count
