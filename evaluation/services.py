"""Evaluation harness service (paper Section VIII).

``evaluate_job`` compares every ranking strategy for one gap-detection job and
produces a metrics table with two clearly separated parts:

* **descriptive** - needs no expert labels. How far each baseline/ablation
  diverges from the full system (rank correlation over *all* gaps). A run with
  no labels still returns this, so an unlabeled corpus yields something honest
  instead of zeros that look like a failed system.
* **quality** - needs expert labels. Rank correlation against expert relevance
  plus precision/recall/MAP/nDCG, computed over the labeled subset only (experts
  realistically label a sample, so unlabeled gaps are excluded rather than
  silently treated as irrelevant).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from evaluation import metrics
from evaluation.models import EvaluationRun, ExpertLabel
from evaluation.strategies import (
    DEFERRED_STRATEGIES,
    FULL_SYSTEM,
    STRATEGIES,
    order_from_scores,
)
from gaps.models import Gap, GapDetectionJob

# A gap counts as "relevant" for precision/recall when experts rate it at least
# this mean relevance and do not predominantly call it trivial. Both knobs are
# overridable per run and echoed into the result so the definition is explicit
# rather than a buried magic constant (paper Section VIII.C).
DEFAULT_MIN_RELEVANCE = 4.0
DEFAULT_MAX_TRIVIAL_FRACTION = 0.5
DEFAULT_K_VALUES = (5, 10)


def aggregate_labels(job: GapDetectionJob) -> dict[int, dict[str, Any]]:
    """Collapse multiple evaluators' labels into one record per gap."""
    rows = ExpertLabel.objects.filter(gap__job=job)
    by_gap: dict[int, list[ExpertLabel]] = defaultdict(list)
    evaluators: set[int] = set()
    for row in rows:
        by_gap[row.gap_id].append(row)
        if row.evaluator_id is not None:
            evaluators.add(row.evaluator_id)

    aggregated: dict[int, dict[str, Any]] = {}
    for gap_id, items in by_gap.items():
        n = len(items)
        aggregated[gap_id] = {
            "relevance": sum(i.relevance for i in items) / n,
            "n_labels": n,
            "plausible_fraction": sum(i.is_plausible for i in items) / n,
            "novel_fraction": sum(i.is_novel for i in items) / n,
            "trivial_fraction": sum(i.is_trivial for i in items) / n,
        }
    aggregated["__evaluators__"] = len(evaluators)  # type: ignore[assignment]
    return aggregated


def _relevant_ids(
    labels: dict[int, dict[str, Any]],
    *,
    min_relevance: float,
    max_trivial_fraction: float,
) -> set[int]:
    return {
        gap_id
        for gap_id, agg in labels.items()
        if isinstance(gap_id, int)
        and agg["relevance"] >= min_relevance
        and agg["trivial_fraction"] <= max_trivial_fraction
    }


def _descriptive(
    score_maps: dict[str, dict[int, float]], gap_ids: Sequence[int]
) -> dict[str, Any]:
    """Divergence of each non-full strategy from the full system over all gaps."""
    full = score_maps[FULL_SYSTEM]
    full_vec = [full[gid] for gid in gap_ids]
    out: dict[str, Any] = {}
    for name, scores in score_maps.items():
        if name == FULL_SYSTEM:
            continue
        vec = [scores[gid] for gid in gap_ids]
        rho, _ = metrics.spearman(full_vec, vec)
        tau, _ = metrics.kendall_tau(full_vec, vec)
        out[name] = {"spearman_vs_full": rho, "kendall_vs_full": tau}
    return out


def _quality(
    score_maps: dict[str, dict[int, float]],
    labels: dict[int, dict[str, Any]],
    labeled_ids: Sequence[int],
    relevant_ids: set[int],
    k_values: Sequence[int],
) -> dict[str, Any]:
    gold = [labels[gid]["relevance"] for gid in labeled_ids]
    gains = {gid: labels[gid]["relevance"] for gid in labeled_ids}
    out: dict[str, Any] = {}
    for name, scores in score_maps.items():
        strat_vec = [scores[gid] for gid in labeled_ids]
        rho, rho_p = metrics.spearman(strat_vec, gold)
        tau, tau_p = metrics.kendall_tau(strat_vec, gold)
        ranked = order_from_scores({gid: scores[gid] for gid in labeled_ids})
        out[name] = {
            "spearman": rho,
            "spearman_p": rho_p,
            "kendall": tau,
            "kendall_p": tau_p,
            "precision_at": {
                str(k): metrics.precision_at_k(ranked, relevant_ids, k)
                for k in k_values
            },
            "recall_at": {
                str(k): metrics.recall_at_k(ranked, relevant_ids, k) for k in k_values
            },
            "map": metrics.average_precision(ranked, relevant_ids),
            "ndcg_at": {
                str(k): metrics.ndcg_at_k(ranked, gains, k) for k in k_values
            },
        }
    return out


def evaluate_job(
    job: GapDetectionJob,
    *,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    min_relevance: float = DEFAULT_MIN_RELEVANCE,
    max_trivial_fraction: float = DEFAULT_MAX_TRIVIAL_FRACTION,
    persist: bool = True,
) -> dict[str, Any]:
    """Compute the evaluation metrics table for a gap-detection job."""
    gaps: list[Gap] = list(
        Gap.objects.filter(job=job).select_related("feasibility_assessment")
    )
    gap_ids = [gap.id for gap in gaps]
    score_maps = {name: fn(gaps) for name, fn in STRATEGIES.items()}

    labels = aggregate_labels(job)
    evaluator_count = labels.pop("__evaluators__", 0)
    labeled_ids = [gid for gid in gap_ids if gid in labels]
    relevant_ids = _relevant_ids(
        labels, min_relevance=min_relevance, max_trivial_fraction=max_trivial_fraction
    )

    config = {
        "k_values": list(k_values),
        "min_relevance": min_relevance,
        "max_trivial_fraction": max_trivial_fraction,
        "relevant_set_definition": (
            f"mean relevance >= {min_relevance} and "
            f"trivial_fraction <= {max_trivial_fraction}"
        ),
        "strategies": list(STRATEGIES),
    }

    quality: dict[str, Any] = {}
    quality_note = ""
    if gap_ids and labeled_ids:
        quality = _quality(
            score_maps, labels, labeled_ids, relevant_ids, k_values
        )
    else:
        quality_note = (
            "no expert labels for this job; quality metrics require ground truth"
        )

    descriptive = _descriptive(score_maps, gap_ids) if gap_ids else {}

    result: dict[str, Any] = {
        "job_id": job.id,
        "config": config,
        "coverage": {
            "total_gaps": len(gap_ids),
            "labeled_gaps": len(labeled_ids),
            "relevant_gaps": len(relevant_ids),
            "evaluators": evaluator_count,
        },
        "descriptive": descriptive,
        "quality": quality,
        "quality_note": quality_note,
        "deferred_strategies": DEFERRED_STRATEGIES,
    }

    if persist:
        run = EvaluationRun.objects.create(
            job=job,
            config=config,
            metrics=result,
            total_gaps=len(gap_ids),
            labeled_gaps=len(labeled_ids),
        )
        result["evaluation_run_id"] = run.id

    return result
