from __future__ import annotations

import logging
import traceback
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from django.db import transaction
from django.utils import timezone

from gaps.models import Gap, GapDetectionJob, GapEvidence
from gaps.services.llm_client import (
    ClassificationResult,
    GapSummary,
    OllamaClient,
)
from gaps.services.phrase_extraction import PhraseHit, extract
from gaps.services.rarity import RarePair, RarityConfig, compute_rare_pairs
from ingestion.models import Document
from mapping.models import Entity, MappingJob


log = logging.getLogger(__name__)


# Priority order used to assign Gap.type from a list of evidence rows.
# Earlier entries win — `future_work` regex beats `limitation` regex,
# regex evidence beats LLM-only, and a bare rare pair (no evidence text)
# falls through to `rare_combination`.
_TYPE_PRIORITY: tuple[tuple[str, str], ...] = (
    (GapEvidence.PhraseType.FUTURE_WORK, Gap.Type.FUTURE_WORK),
    (GapEvidence.PhraseType.LIMITATION, Gap.Type.LIMITATION),
    (GapEvidence.PhraseType.UNDEREXPLORED, Gap.Type.UNDEREXPLORED_TOPIC),
    (GapEvidence.PhraseType.REMAINS_UNCLEAR, Gap.Type.UNDEREXPLORED_TOPIC),
    (GapEvidence.PhraseType.IMPLICIT_LLM, Gap.Type.UNDEREXPLORED_TOPIC),
)

_LLM_PHRASE_TYPES = {
    GapEvidence.PhraseType.FUTURE_WORK,
    GapEvidence.PhraseType.LIMITATION,
    GapEvidence.PhraseType.UNDEREXPLORED,
    GapEvidence.PhraseType.REMAINS_UNCLEAR,
}

_MAX_QUOTES_FOR_SUMMARY = 3


@dataclass
class _EvidenceRow:
    document_id: int
    phrase_type: str
    quote: str
    llm_confidence: float
    llm_raw: dict


def resolve_documents(mapping_job: MappingJob) -> list[Document]:
    """Return the documents that participated in the mapping job."""
    doc_ids = list((mapping_job.document_filter or {}).get("document_ids") or [])
    if not doc_ids:
        return []
    return list(Document.objects.filter(id__in=doc_ids).order_by("id"))


_PROGRESS_EVERY = 5


def _classify_documents(
    documents: Sequence[Document],
    ollama: OllamaClient,
    job: GapDetectionJob | None = None,
) -> tuple[dict[int, ClassificationResult], int, int]:
    """Run the LLM classifier on every doc; return per-doc result + counters.

    This is the dominant cost (one LLM call per abstract); it writes live
    progress into `job.stats["progress"]` every few docs so the UI can show
    "classifying 40/115" instead of a frozen spinner. Failures propagate — the
    pipeline orchestrator will mark the job FAILED.
    """
    results: dict[int, ClassificationResult] = {}
    calls = 0
    cache_hits = 0
    total = len(documents)
    for i, doc in enumerate(documents, 1):
        if doc.abstract:
            result = ollama.classify_abstract(doc.title or "", doc.abstract)
            results[doc.id] = result
            if result.cached:
                cache_hits += 1
            else:
                calls += 1
        if job is not None and (i % _PROGRESS_EVERY == 0 or i == total):
            job.stats = {
                **(job.stats or {}),
                "progress": {"stage": "classifying", "done": i, "total": total},
            }
            job.save(update_fields=["stats"])
    return results, calls, cache_hits


def _regex_hits_by_doc(
    hits: Sequence[PhraseHit],
) -> dict[int, list[PhraseHit]]:
    by_doc: dict[int, list[PhraseHit]] = defaultdict(list)
    for h in hits:
        by_doc[h.document_id].append(h)
    return by_doc


def _llm_phrases_for_doc(
    classification: ClassificationResult | None,
) -> list[_EvidenceRow]:
    """Convert an LLM ClassificationResult into evidence rows for one doc."""
    if classification is None:
        return []
    rows: list[_EvidenceRow] = []
    for phrase in classification.gap_phrases or []:
        ptype = phrase.get("phrase_type")
        if ptype not in _LLM_PHRASE_TYPES:
            ptype = GapEvidence.PhraseType.IMPLICIT_LLM
        rows.append(
            _EvidenceRow(
                document_id=-1,  # filled by caller
                phrase_type=ptype,
                quote=str(phrase.get("quote", "")),
                llm_confidence=float(phrase.get("confidence", 0.0) or 0.0),
                llm_raw=classification.raw,
            )
        )
    if not rows and classification.has_implicit_gap:
        rows.append(
            _EvidenceRow(
                document_id=-1,
                phrase_type=GapEvidence.PhraseType.IMPLICIT_LLM,
                quote="",
                llm_confidence=0.0,
                llm_raw=classification.raw,
            )
        )
    return rows


def _evidence_for_pair(
    pair: RarePair,
    regex_by_doc: dict[int, list[PhraseHit]],
    classifications: dict[int, ClassificationResult],
) -> list[_EvidenceRow]:
    """Collect regex + LLM evidence rows for one rare pair.

    v1 cut: evidence is restricted to the pair's `support_doc_ids` (docs
    where both entities co-occur). The LLM's `candidate_gap_topics`
    free-text matching against entity names is deferred to v2.
    """
    rows: list[_EvidenceRow] = []
    for doc_id in pair.support_doc_ids:
        for h in regex_by_doc.get(doc_id, ()):
            rows.append(
                _EvidenceRow(
                    document_id=doc_id,
                    phrase_type=h.phrase_type,
                    quote=h.quote,
                    llm_confidence=0.0,
                    llm_raw={},
                )
            )
        for row in _llm_phrases_for_doc(classifications.get(doc_id)):
            rows.append(
                _EvidenceRow(
                    document_id=doc_id,
                    phrase_type=row.phrase_type,
                    quote=row.quote,
                    llm_confidence=row.llm_confidence,
                    llm_raw=row.llm_raw,
                )
            )
    return rows


def _classify_gap_type(rows: Sequence[_EvidenceRow]) -> str:
    present = {r.phrase_type for r in rows}
    for evidence_type, gap_type in _TYPE_PRIORITY:
        if evidence_type in present:
            return gap_type
    return Gap.Type.RARE_COMBINATION


def _quotes_for_summary(rows: Sequence[_EvidenceRow]) -> list[str]:
    seen: set[str] = set()
    quotes: list[str] = []
    for r in rows:
        q = (r.quote or "").strip()
        if not q or q in seen:
            continue
        seen.add(q)
        quotes.append(q)
        if len(quotes) >= _MAX_QUOTES_FOR_SUMMARY:
            break
    return quotes


def _mean_citations(
    doc_ids: set[int], citations_by_doc: dict[int, int | None]
) -> float:
    """Mean citation count over support docs that report one, 0.0 otherwise.

    Docs whose source never exposed citations (arXiv, ACL) contribute nothing
    rather than a zero, so a gap is not penalised merely for being grounded in
    sources without citation metadata. Note citations are an age-confounded
    proxy: recent papers accrue fewer regardless of quality (paper Section III.D).
    """
    counts = [
        citations_by_doc[d] for d in doc_ids if citations_by_doc.get(d) is not None
    ]
    return sum(counts) / len(counts) if counts else 0.0


def _persist_gap(
    job: GapDetectionJob,
    pair: RarePair,
    entity_a: Entity,
    entity_b: Entity,
    rows: Sequence[_EvidenceRow],
    summary: GapSummary,
    gap_type: str,
    citations_by_doc: dict[int, int | None],
) -> Gap:
    support_doc_ids = {r.document_id for r in rows}
    with transaction.atomic():
        gap = Gap.objects.create(
            job=job,
            type=gap_type,
            entity_a=entity_a,
            entity_b=entity_b,
            rarity_score=pair.rarity_score,
            support_count=len(support_doc_ids),
            mean_citations=_mean_citations(support_doc_ids, citations_by_doc),
            summary=summary.summary,
            rationale=summary.rationale,
        )
        GapEvidence.objects.bulk_create(
            [
                GapEvidence(
                    gap=gap,
                    document_id=r.document_id,
                    phrase_type=r.phrase_type,
                    quote=r.quote,
                    llm_confidence=r.llm_confidence,
                    llm_raw=r.llm_raw or {},
                )
                for r in rows
            ]
        )
    return gap


def run_gap_detection_pipeline(
    job: GapDetectionJob,
    mapping_job: MappingJob,
    ollama: OllamaClient,
    *,
    rarity_config: RarityConfig | None = None,
    max_gaps: int | None = None,
) -> GapDetectionJob:
    """Run the full gap-detection pipeline under a single GapDetectionJob.

    Stages: rarity → phrase extract → LLM classify → merge evidence →
    type assignment → LLM summarize → persist Gap + GapEvidence.

    Raises on failure after marking the job FAILED. The Celery task wraps
    this so retries/visibility behave like the mapping pipeline.
    """
    job.status = GapDetectionJob.Status.RUNNING
    job.error = ""
    job.llm_model = ollama.model
    job.llm_base_url = ollama.base_url
    job.stats = {**(job.stats or {})}
    job.save(update_fields=["status", "error", "llm_model", "llm_base_url", "stats"])

    try:
        documents = resolve_documents(mapping_job)
        if not documents:
            raise ValueError("mapping job has no documents to analyze")

        job.stats = {**job.stats, "documents": len(documents)}
        job.save(update_fields=["stats"])

        citations_by_doc = {d.id: d.citation_count for d in documents}

        rare_pairs = compute_rare_pairs(mapping_job, rarity_config)
        regex_hits = extract(documents)
        regex_by_doc = _regex_hits_by_doc(regex_hits)
        classifications, llm_calls, llm_cache_hits = _classify_documents(
            documents, ollama, job=job
        )

        job.stats = {
            **job.stats,
            "rare_pairs": len(rare_pairs),
            "regex_hits": len(regex_hits),
            "llm_calls": llm_calls,
            "llm_cache_hits": llm_cache_hits,
        }
        job.save(update_fields=["stats"])

        if max_gaps is not None:
            rare_pairs = rare_pairs[:max_gaps]

        # Pre-fetch entities so we don't hit the DB once per pair.
        entity_ids = {p.entity_a_id for p in rare_pairs} | {
            p.entity_b_id for p in rare_pairs
        }
        entities = {e.id: e for e in Entity.objects.filter(id__in=entity_ids)}

        gaps_created = 0
        for pair in rare_pairs:
            entity_a = entities[pair.entity_a_id]
            entity_b = entities[pair.entity_b_id]
            rows = _evidence_for_pair(pair, regex_by_doc, classifications)
            gap_type = _classify_gap_type(rows)
            summary = ollama.summarize_gap(
                entity_a.name,
                entity_b.name,
                _quotes_for_summary(rows),
            )
            _persist_gap(
                job,
                pair,
                entity_a,
                entity_b,
                rows,
                summary,
                gap_type,
                citations_by_doc,
            )
            gaps_created += 1

        job.stats = {**job.stats, "gaps_created": gaps_created}
        job.status = GapDetectionJob.Status.SUCCESS
        job.finished_at = timezone.now()
        job.save(update_fields=["stats", "status", "finished_at"])
    except Exception as exc:
        log.exception("gap-detection pipeline failed for job=%s", job.id)
        job.status = GapDetectionJob.Status.FAILED
        job.error = f"{exc}\n{traceback.format_exc()}"
        job.finished_at = timezone.now()
        job.save(update_fields=["status", "error", "finished_at"])
        raise

    return job
