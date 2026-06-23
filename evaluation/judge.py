"""LLM-as-judge: an automatic evaluator for candidate gaps.

This produces the quality ground truth the harness measures against, using an LLM
as the evaluator instead of recruiting human annotators. It is disclosed as such
in the paper. Each gap is scored on a 1-5 relevance scale plus plausibility,
novelty, and triviality flags, grounded in the gap and its extracted evidence;
the verdicts are persisted as :class:`~evaluation.models.ExpertLabel` rows under a
dedicated ``llm-judge`` evaluator so :func:`evaluation.services.evaluate_job`
aggregates them exactly like human labels.
"""

from __future__ import annotations

import logging
import os

from django.contrib.auth import get_user_model

from agents.guardrails import sanitize_ingested_text
from agents.llm import LLMGateway, build_gateway
from evaluation.models import ExpertLabel
from gaps.models import Gap, GapDetectionJob

log = logging.getLogger(__name__)

JUDGE_PROMPT_VERSION = "llm-judge-v1"
JUDGE_USERNAME = "llm-judge"

_SYSTEM = """You are a strict, discriminating senior researcher evaluating a candidate research gap as a future-work direction. Be calibrated and use the FULL 1-5 range; most candidates are not 5s.
- 5: precise and specific (names concrete methods/tasks/datasets), clearly grounded in the supplied evidence, and clearly worth pursuing.
- 4: specific and solid but with a minor weakness.
- 3: plausible but generic, or only weakly grounded in the evidence.
- 2: vague, broad, or largely unsupported by the evidence.
- 1: trivial, incorrect, or unsupported.
Penalize gaps that are generic, that could be written without reading these papers, or that lack supporting evidence; reward specificity and grounding. Mark is_trivial=true for generic or obvious gaps.
Use only the gap and its supplied evidence; do not assume facts that are not present.
Output JSON exactly as: {"relevance": <1-5>, "is_plausible": <bool>, "is_novel": <bool>, "is_trivial": <bool>, "notes": "<short justification>"}"""


def judge_model() -> str | None:
    """Return the dedicated judge model id, or None to reuse ``LLM_MODEL``.

    Reading ``JUDGE_LLM_MODEL`` lets the evaluation use a different model from the
    one that generated the gaps, reducing self-preference bias.
    """
    return os.environ.get("JUDGE_LLM_MODEL") or None


def judge_gap(gap: Gap, gateway: LLMGateway) -> dict:
    """Score a single gap with the LLM judge.

    Args:
        gap: The gap to evaluate (its evidence is used for grounding).
        gateway: The LLM gateway backing the judge.

    Returns:
        A normalized verdict dict with ``relevance`` (1-5 int) and the boolean
        flags ``is_plausible`` / ``is_novel`` / ``is_trivial`` plus ``notes``.
    """
    evidence = (
        "\n".join(
            f"- ({e.phrase_type}) {sanitize_ingested_text(e.quote or '')}"
            for e in gap.evidence.all()[:5]
        )
        or "(no extracted evidence)"
    )
    entity_a = gap.entity_a.name if gap.entity_a else ""
    entity_b = gap.entity_b.name if gap.entity_b else ""
    user = (
        f"Entities: {entity_a} / {entity_b}\n"
        f"Type: {gap.type}\n"
        f"Summary: {sanitize_ingested_text(gap.summary or '')}\n"
        f"Rationale: {sanitize_ingested_text(gap.rationale or '')}\n"
        f"Evidence:\n{evidence}"
    )
    parsed, _ = gateway.chat_json(kind="llm-judge", system=_SYSTEM, user=user)
    try:
        relevance = max(1, min(5, int(round(float(parsed.get("relevance", 3))))))
    except ValueError, TypeError:
        relevance = 3
    return {
        "relevance": relevance,
        "is_plausible": bool(parsed.get("is_plausible", False)),
        "is_novel": bool(parsed.get("is_novel", False)),
        "is_trivial": bool(parsed.get("is_trivial", False)),
        "notes": str(parsed.get("notes", ""))[:500],
    }


def judge_job(
    gap_job_id: int, gateway: LLMGateway | None = None, *, force_refresh: bool = False
) -> dict:
    """Judge every gap of a job and persist the verdicts as expert labels.

    Args:
        gap_job_id: The gap-detection job whose gaps are judged.
        gateway: Optional LLM gateway; built from ``JUDGE_LLM_MODEL``/``LLM_MODEL``
            when omitted.
        force_refresh: When ``True``, bypass the response cache.

    Returns:
        A summary dict with the number of gaps judged and the judge model id.
    """
    job = GapDetectionJob.objects.get(pk=gap_job_id)
    gateway = gateway or build_gateway(
        model=judge_model(), prompt_version=JUDGE_PROMPT_VERSION
    )
    user_model = get_user_model()
    judge_user, _ = user_model.objects.get_or_create(
        username=JUDGE_USERNAME, defaults={"email": "llm-judge@example.com"}
    )
    gaps = list(
        Gap.objects.filter(job=job)
        .select_related("entity_a", "entity_b")
        .prefetch_related("evidence")
    )
    judged = 0
    for gap in gaps:
        verdict = judge_gap(gap, gateway)
        ExpertLabel.objects.update_or_create(
            gap=gap,
            evaluator=judge_user,
            defaults={
                "relevance": verdict["relevance"],
                "is_plausible": verdict["is_plausible"],
                "is_novel": verdict["is_novel"],
                "is_trivial": verdict["is_trivial"],
                "notes": verdict["notes"],
            },
        )
        judged += 1
    return {"job_id": job.id, "judged": judged, "judge_model": gateway.model}


def judgement_summary(gap_job_id: int) -> dict:
    """Summarize the LLM-judge verdicts for a job (for cross-system comparison).

    Args:
        gap_job_id: The gap-detection job to summarize.

    Returns:
        Job-level means/fractions over the judged gaps: ``n``, ``mean_relevance``,
        ``useful_frac`` (relevance >= 4), ``plausible_frac``, ``novel_frac``,
        ``trivial_frac``.
    """
    labels = list(ExpertLabel.objects.filter(gap__job_id=gap_job_id))
    n = len(labels)
    if n == 0:
        return {
            "n": 0,
            "mean_relevance": None,
            "useful_frac": None,
            "plausible_frac": None,
            "novel_frac": None,
            "trivial_frac": None,
        }
    return {
        "n": n,
        "mean_relevance": round(sum(label.relevance for label in labels) / n, 3),
        "useful_frac": round(sum(label.relevance >= 4 for label in labels) / n, 3),
        "plausible_frac": round(sum(label.is_plausible for label in labels) / n, 3),
        "novel_frac": round(sum(label.is_novel for label in labels) / n, 3),
        "trivial_frac": round(sum(label.is_trivial for label in labels) / n, 3),
    }
