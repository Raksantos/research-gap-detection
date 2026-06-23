"""Single-prompt LLM baselines: the "vs one prompt" comparison.

Two baselines, each a single LLM call, used to contrast the multi-agent pipeline
with naive prompting:

* :func:`generate_single_prompt_gaps` asks one prompt to read the corpus and list
  candidate gaps; the result is persisted as a baseline ``GapDetectionJob`` so the
  same LLM-judge and evaluation machinery score it against the full system.
* :func:`rank_single_prompt` asks one prompt to rank the system's own detected
  gaps; the scores feed the ``single_agent`` ranking ablation in
  :func:`evaluation.services.evaluate_job`.
"""

from __future__ import annotations

import logging

from django.db import transaction

from agents.guardrails import sanitize_ingested_text
from agents.llm import LLMGateway, build_gateway
from gaps.models import Gap, GapDetectionJob
from ingestion.models import Document
from mapping.models import MappingJob

log = logging.getLogger(__name__)

SINGLE_PROMPT_VERSION = "single-prompt-v1"

_MAX_DOCS = 40
_MAX_ABSTRACT_CHARS = 600

_GEN_SYSTEM = """You are a research assistant. Given titles and abstracts from a body of literature, identify the most important candidate research gaps: under-explored combinations, missing experiments or baselines, stated limitations, or open problems.
Output JSON exactly as: {"gaps": [{"summary": "<one-sentence gap>", "rationale": "<2-3 sentences grounded in the abstracts>"}]}
List at most %(n)d gaps, most promising first. Ground every gap in the provided text; do not invent papers, datasets, or results."""

_RANK_SYSTEM = """You rank candidate research gaps by how promising they are to pursue, weighing relevance, novelty, and feasibility together.
Output JSON exactly as: {"ranking": [{"id": <gap id>, "score": <number between 0 and 1>}]}
Assign a score to every gap id you are given; higher means more promising."""


def _corpus_block(mapping_job: MappingJob) -> str:
    """Render the mapping job's corpus as a compact title+abstract listing."""
    doc_ids = list((mapping_job.document_filter or {}).get("document_ids") or [])
    docs = Document.objects.filter(id__in=doc_ids).order_by("id")[:_MAX_DOCS]
    lines = []
    for doc in docs:
        abstract = sanitize_ingested_text(doc.abstract or "")[:_MAX_ABSTRACT_CHARS]
        title = sanitize_ingested_text(doc.title or "")
        lines.append(f"- {title}: {abstract}")
    return "\n".join(lines)


def generate_single_prompt_gaps(
    mapping_job_id: int,
    gateway: LLMGateway | None = None,
    *,
    max_gaps: int = 12,
) -> GapDetectionJob:
    """Generate candidate gaps from the corpus with a single LLM prompt.

    Args:
        mapping_job_id: The mapping job whose corpus is read.
        gateway: Optional LLM gateway; built from the environment when omitted.
        max_gaps: Maximum number of gaps to persist.

    Returns:
        A baseline :class:`~gaps.models.GapDetectionJob` whose gaps carry only a
        summary and rationale (no entities, evidence, or feasibility).
    """
    mapping_job = MappingJob.objects.select_related("project").get(pk=mapping_job_id)
    gateway = gateway or build_gateway(prompt_version=SINGLE_PROMPT_VERSION)
    parsed, _ = gateway.chat_json(
        kind="single-prompt-gen",
        system=_GEN_SYSTEM % {"n": max_gaps},
        user=f"Literature:\n{_corpus_block(mapping_job)}",
    )
    items = parsed.get("gaps", []) if isinstance(parsed, dict) else []
    with transaction.atomic():
        job = GapDetectionJob.objects.create(
            project=mapping_job.project,
            mapping_job=mapping_job,
            status=GapDetectionJob.Status.SUCCESS,
            llm_model=gateway.model,
            stats={"baseline": "single_prompt", "llm_usage": dict(gateway.usage)},
        )
        created = 0
        for item in items[:max_gaps]:
            summary = str(item.get("summary", "")).strip()
            if not summary:
                continue
            Gap.objects.create(
                job=job,
                type=Gap.Type.UNDEREXPLORED_TOPIC,
                summary=summary,
                rationale=str(item.get("rationale", "")),
                rarity_score=0.0,
                support_count=0,
            )
            created += 1
        job.stats = {**job.stats, "gaps_created": created}
        job.save(update_fields=["stats"])
    return job


def rank_single_prompt(
    gap_job_id: int, gateway: LLMGateway | None = None
) -> dict[str, float]:
    """Rank a job's detected gaps with a single holistic LLM prompt.

    Args:
        gap_job_id: The gap-detection job whose gaps are ranked.
        gateway: Optional LLM gateway; built from the environment when omitted.

    Returns:
        A mapping of ``str(gap_id) -> score`` (also stored in
        ``job.stats['single_agent_ranking']`` for the evaluation harness).
    """
    job = GapDetectionJob.objects.get(pk=gap_job_id)
    gateway = gateway or build_gateway(prompt_version=SINGLE_PROMPT_VERSION)
    gaps = list(Gap.objects.filter(job=job).order_by("id"))
    listing = "\n".join(f"id={g.id}: {g.summary or '(no summary)'}" for g in gaps)
    parsed, _ = gateway.chat_json(
        kind="single-prompt-rank",
        system=_RANK_SYSTEM,
        user=f"Gaps:\n{listing}",
    )
    ranking = parsed.get("ranking", []) if isinstance(parsed, dict) else []
    scores: dict[str, float] = {}
    for row in ranking:
        try:
            scores[str(int(row["id"]))] = float(row.get("score", 0.0))
        except KeyError, ValueError, TypeError:
            continue
    job.stats = {**(job.stats or {}), "single_agent_ranking": scores}
    job.save(update_fields=["stats"])
    return scores
