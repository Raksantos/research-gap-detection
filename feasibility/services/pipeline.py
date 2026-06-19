from __future__ import annotations

import os

from django.db import transaction

from feasibility.models import FeasibilityAssessment
from feasibility.services.attackability import assess_attackability
from feasibility.services.common import normalize_weights
from feasibility.services.complexity_estimator import estimate_complexity
from feasibility.services.cost_estimator import estimate_cost
from feasibility.services.external_clients import GitHubClient, HuggingFaceClient
from feasibility.services.llm_justifier import justify_assessment
from feasibility.services.maturity_estimator import estimate_maturity
from gaps.models import Gap, GapDetectionJob

from agents.llm import LLMGateway
from agents.llm import build_gateway as _build_gateway


FEASIBILITY_PROMPT_VERSION = "feasibility-v1"


def build_gateway(model: str | None = None) -> LLMGateway:
    """Build an LLM gateway configured for feasibility prompts.

    Args:
        model: Explicit LiteLLM model id; falls back to ``FEASIBILITY_LLM_MODEL``
            then the shared ``LLM_MODEL`` default.

    Returns:
        A configured :class:`~agents.llm.LLMGateway` namespaced to the feasibility
        prompt version so its cached responses stay isolated from other families.
    """
    return _build_gateway(
        model=model or os.environ.get("FEASIBILITY_LLM_MODEL"),
        prompt_version=os.environ.get(
            "FEASIBILITY_PROMPT_VERSION", FEASIBILITY_PROMPT_VERSION
        ),
    )


def _overall(scores: dict[str, float], weights: dict[str, float]) -> float:
    return sum(scores[key] * weights[key] for key in weights)


def run_feasibility_assessment(
    gap_detection_job_id: int,
    weights: dict[str, float] | None = None,
    max_gaps: int | None = None,
    *,
    gateway: LLMGateway | None = None,
    hf: HuggingFaceClient | None = None,
    gh: GitHubClient | None = None,
    force_refresh: bool = False,
) -> list[FeasibilityAssessment]:
    job = GapDetectionJob.objects.get(pk=gap_detection_job_id)
    normalized_weights = normalize_weights(weights)
    gateway = gateway or build_gateway(None)
    hf = hf or HuggingFaceClient()
    gh = gh or GitHubClient()

    qs = (
        Gap.objects.filter(job=job)
        .select_related("entity_a", "entity_b", "topic")
        .order_by("-rarity_score", "id")
    )
    if max_gaps is not None:
        qs = qs[:max_gaps]

    from agents.researcher import ResearcherAgent

    researcher = ResearcherAgent(hf=hf, gh=gh)
    assessments: list[FeasibilityAssessment] = []
    for gap in qs:
        research = researcher.research_gap(gap, force_refresh=force_refresh)
        dataset_score = research.dataset_score
        matched_datasets = research.matched_datasets
        benchmark_score = research.benchmark_score
        matched_benchmarks = research.matched_benchmarks
        framework_score = research.framework_score
        matched_frameworks = research.matched_frameworks
        dataset_failed = research.external_lookup_failed["huggingface"]
        framework_failed = research.external_lookup_failed["github"]
        cost = estimate_cost(gap, gateway, force_refresh=force_refresh)
        complexity = estimate_complexity(gap, gateway, force_refresh=force_refresh)
        maturity = estimate_maturity(gap, gateway, force_refresh=force_refresh)

        scores = {
            "dataset": dataset_score,
            "benchmark": benchmark_score,
            "framework": framework_score,
            "cost": cost.score,
            "complexity": complexity.score,
            "maturity": maturity.score,
        }
        overall_score = _overall(scores, normalized_weights)
        attackability = assess_attackability(
            gap,
            scores=scores | {"overall": overall_score},
            complexity_tier=complexity.tier,
            matched_datasets=matched_datasets,
            matched_benchmarks=matched_benchmarks,
            matched_frameworks=matched_frameworks,
            gateway=gateway,
            force_refresh=force_refresh,
        )
        justification = justify_assessment(
            gap,
            gateway,
            scores=scores | {"overall": overall_score},
            matched_datasets=matched_datasets,
            matched_benchmarks=matched_benchmarks,
            matched_frameworks=matched_frameworks,
            cost_tier=cost.tier,
            complexity_tier=complexity.tier,
            maturity_tier=maturity.tier,
            force_refresh=force_refresh,
        )

        llm_raw = {
            "cost": cost.raw,
            "complexity": complexity.raw,
            "maturity": maturity.raw,
            "justification": justification.raw,
            "researcher_reasoning": research.reasoning_steps,
            "attackability_reasoning": attackability.reasoning_steps,
            "cache": {
                "cost": cost.cached,
                "complexity": complexity.cached,
                "maturity": maturity.cached,
                "justification": justification.cached,
            },
            "external_lookup_failed": {
                "huggingface": dataset_failed,
                "github": framework_failed,
            },
        }
        with transaction.atomic():
            assessment, _ = FeasibilityAssessment.objects.update_or_create(
                gap=gap,
                defaults={
                    "dataset_score": dataset_score,
                    "benchmark_score": benchmark_score,
                    "framework_score": framework_score,
                    "cost_score": cost.score,
                    "complexity_score": complexity.score,
                    "maturity_score": maturity.score,
                    "overall_score": overall_score,
                    "cost_tier": cost.tier,
                    "complexity_tier": complexity.tier,
                    "maturity_tier": maturity.tier,
                    "matched_datasets": matched_datasets,
                    "matched_benchmarks": matched_benchmarks,
                    "matched_frameworks": matched_frameworks,
                    "justification": justification.justification,
                    "is_attackable": attackability.is_attackable,
                    "attackable_reasoning": attackability.reasoning,
                    "area_constraints": attackability.area_constraints,
                    "config": {
                        "weights": normalized_weights,
                        "llm_model": gateway.model,
                        "prompt_version": gateway.prompt_version,
                    },
                    "llm_model": gateway.model,
                    "llm_raw": llm_raw,
                },
            )
        assessments.append(assessment)
    return assessments
