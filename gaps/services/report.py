from __future__ import annotations

from typing import Any

from django.core.exceptions import ObjectDoesNotExist
from django.utils import timezone

from gaps.models import Gap, GapDetectionJob

# Confidence levels for a candidate opportunity (paper, Section IX governance:
# "the system should abstain or lower confidence when evidence is weak or
# contradictory"). ABSTAIN means we surface the gap but withhold a confident
# recommendation because the corpus offers no supporting evidence.
HIGH = "high"
MEDIUM = "medium"
LOW = "low"
ABSTAIN = "abstain"

# Thresholds tuning the mapping from corpus signal to a confidence label.
_HIGH_SUPPORT = 2
_HIGH_STRENGTH = 0.66
_MEDIUM_STRENGTH = 0.33


def _entity_ref(entity) -> dict[str, Any] | None:
    if entity is None:
        return None
    return {"id": entity.id, "type": entity.type, "name": entity.name}


def _evidence_strength(evidence_rows: list) -> float:
    """Mean LLM confidence across the extracted evidence, 0.0 when there is none."""
    confidences = [e.llm_confidence for e in evidence_rows if e.llm_confidence]
    if not confidences:
        return 0.0
    return sum(confidences) / len(confidences)


def classify_confidence(support_count: int, evidence_rows: list) -> tuple[str, str]:
    """Map corpus support and extracted-evidence strength to a confidence label.

    Returns ``(level, reason)``. The system abstains when there is neither
    corpus co-occurrence support nor any extracted evidence, since a confident
    recommendation would then be unsupported (Section IX).
    """
    n_evidence = len(evidence_rows)
    strength = _evidence_strength(evidence_rows)
    if support_count <= 0 and n_evidence == 0:
        return ABSTAIN, "no corpus support and no extracted evidence"
    if support_count >= _HIGH_SUPPORT and strength >= _HIGH_STRENGTH:
        return HIGH, f"support={support_count}, evidence_strength={strength:.2f}"
    if support_count >= 1 and (strength >= _MEDIUM_STRENGTH or n_evidence >= 1):
        return MEDIUM, f"support={support_count}, evidence_strength={strength:.2f}"
    return (
        LOW,
        f"support={support_count}, evidence_strength={strength:.2f}, "
        f"evidence={n_evidence}",
    )


def _feasibility(assessment) -> dict[str, Any] | None:
    if assessment is None:
        return None
    return {
        "overall_score": assessment.overall_score,
        "dataset_score": assessment.dataset_score,
        "benchmark_score": assessment.benchmark_score,
        "framework_score": assessment.framework_score,
        "cost_score": assessment.cost_score,
        "complexity_score": assessment.complexity_score,
        "maturity_score": assessment.maturity_score,
        "cost_tier": assessment.cost_tier,
        "complexity_tier": assessment.complexity_tier,
        "maturity_tier": assessment.maturity_tier,
        "matched_datasets": assessment.matched_datasets or [],
        "matched_benchmarks": assessment.matched_benchmarks or [],
        "matched_frameworks": assessment.matched_frameworks or [],
        "justification": assessment.justification or "",
    }


def _extracted_fact(evidence) -> dict[str, Any]:
    """An evidence row presented as an extracted fact (governance: keep
    extracted facts distinct from inferred opportunities)."""
    return {
        "document_id": evidence.document_id,
        "title": evidence.document.title or "",
        "doi": evidence.document.doi,
        "url": evidence.document.url,
        "phrase_type": evidence.phrase_type,
        "quote": evidence.quote or "",
        "llm_confidence": evidence.llm_confidence,
    }


def _assessment(gap: Gap):
    """The feasibility assessment for a gap, or None. The reverse one-to-one
    raises ObjectDoesNotExist (not AttributeError) when absent."""
    try:
        return gap.feasibility_assessment
    except ObjectDoesNotExist:
        return None


def _opportunity(gap: Gap, evidence_rows: list) -> dict[str, Any]:
    level, reason = classify_confidence(gap.support_count, evidence_rows)
    assessment = _assessment(gap)
    return {
        "rank": gap.priority_rank,
        "gap_id": gap.id,
        "type": gap.type,
        "entity_a": _entity_ref(gap.entity_a),
        "entity_b": _entity_ref(gap.entity_b),
        "confidence": {"level": level, "reason": reason},
        # The inferred opportunity, kept separate from the extracted facts so a
        # reviewer can tell apart what the corpus states from what the system
        # proposes (Section IX).
        "inferred": {
            "summary": gap.summary or "",
            "rationale": gap.rationale or "",
        },
        "rarity_score": gap.rarity_score,
        "support_count": gap.support_count,
        "feasibility": _feasibility(assessment),
        "extracted_facts": [_extracted_fact(e) for e in evidence_rows],
    }


def _sort_key(gap: Gap):
    # Ranked gaps first (ascending rank); unranked fall back to rarity/support.
    ranked = gap.priority_rank is not None
    return (
        not ranked,
        gap.priority_rank if ranked else 0,
        -gap.rarity_score,
        -gap.support_count,
        gap.id,
    )


def build_report(job: GapDetectionJob, *, top_n: int | None = None) -> dict[str, Any]:
    """Consolidate a gap-detection job into an auditable, evidence-grounded report.

    This is the paper's final pipeline stage (Fig. 1, "Explanation"): a single
    read-model that joins each candidate opportunity to its prioritization,
    feasibility assessment, confidence label, and the corpus evidence behind it.
    It is computed live from the persisted rows so it always reflects the
    current state and never duplicates the source of truth.
    """
    gaps = list(
        Gap.objects.filter(job=job)
        .select_related("entity_a", "entity_b", "feasibility_assessment")
        .prefetch_related("evidence__document")
    )
    gaps.sort(key=_sort_key)

    confidence_summary = {HIGH: 0, MEDIUM: 0, LOW: 0, ABSTAIN: 0}
    opportunities: list[dict[str, Any]] = []
    assessed = 0
    for gap in gaps:
        evidence_rows = list(gap.evidence.all())
        opportunity = _opportunity(gap, evidence_rows)
        confidence_summary[opportunity["confidence"]["level"]] += 1
        if opportunity["feasibility"] is not None:
            assessed += 1
        opportunities.append(opportunity)

    if top_n is not None:
        opportunities = opportunities[:top_n]

    return {
        "job_id": job.id,
        "generated_at": timezone.now().isoformat(),
        "confidence_summary": confidence_summary,
        "metrics": _metrics(job, gaps, assessed, confidence_summary),
        "opportunities": opportunities,
    }


def _metrics(
    job: GapDetectionJob,
    gaps: list[Gap],
    assessed: int,
    confidence_summary: dict[str, int],
) -> dict[str, Any]:
    """Operational metrics for the run (paper, Section VIII.B)."""
    runtime = None
    if job.finished_at and job.created_at:
        runtime = (job.finished_at - job.created_at).total_seconds()
    return {
        "runtime_seconds": runtime,
        "total_gaps": len(gaps),
        "assessed_gaps": assessed,
        "ranked_gaps": sum(1 for g in gaps if g.priority_rank is not None),
        "abstained": confidence_summary[ABSTAIN],
        # Preserve the per-stage intermediate stats for auditability (Section IX).
        "pipeline_stats": job.stats or {},
    }


def report_digest(job: GapDetectionJob) -> dict[str, Any]:
    """A compact summary of the report for embedding in orchestration state.

    Keeps the full opportunity list out of the graph's persisted ``stats`` while
    still recording that the explanation stage ran, plus its headline figures.
    """
    report = build_report(job)
    return {
        "confidence_summary": report["confidence_summary"],
        "metrics": report["metrics"],
        "top": [
            {"rank": o["rank"], "gap_id": o["gap_id"]}
            for o in report["opportunities"][:10]
        ],
    }
