from __future__ import annotations

import os

from django.db import transaction

from feasibility.models import FeasibilityAssessment
from feasibility.services.benchmark_check import assess_benchmark_availability
from feasibility.services.common import normalize_weights
from feasibility.services.complexity_estimator import estimate_complexity
from feasibility.services.cost_estimator import estimate_cost
from feasibility.services.dataset_check import assess_dataset_availability
from feasibility.services.external_clients import GitHubClient, HuggingFaceClient
from feasibility.services.framework_check import assess_framework_availability
from feasibility.services.llm_justifier import justify_assessment
from feasibility.services.maturity_estimator import estimate_maturity
from gaps.models import Gap, GapDetectionJob
from gaps.services.llm_client import DEFAULT_BASE_URL, DEFAULT_MODEL, OllamaClient


FEASIBILITY_PROMPT_VERSION = "feasibility-v1"


def build_ollama(model: str | None = None) -> OllamaClient:
    return OllamaClient(
        base_url=os.environ.get("OLLAMA_BASE_URL", DEFAULT_BASE_URL),
        model=model
        or os.environ.get("FEASIBILITY_LLM_MODEL")
        or os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL),
        timeout_seconds=float(os.environ.get("OLLAMA_TIMEOUT_SECONDS", "60")),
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
    ollama: OllamaClient | None = None,
    hf: HuggingFaceClient | None = None,
    gh: GitHubClient | None = None,
    force_refresh: bool = False,
) -> list[FeasibilityAssessment]:
    job = GapDetectionJob.objects.get(pk=gap_detection_job_id)
    normalized_weights = normalize_weights(weights)
    ollama = ollama or build_ollama(None)
    hf = hf or HuggingFaceClient()
    gh = gh or GitHubClient()

    qs = (
        Gap.objects.filter(job=job)
        .select_related("entity_a", "entity_b", "topic")
        .order_by("-rarity_score", "id")
    )
    if max_gaps is not None:
        qs = qs[:max_gaps]

    assessments: list[FeasibilityAssessment] = []
    for gap in qs:
        dataset_score, matched_datasets, dataset_failed = assess_dataset_availability(
            gap, hf, force_refresh=force_refresh
        )
        benchmark_score, matched_benchmarks = assess_benchmark_availability(gap)
        framework_score, matched_frameworks, framework_failed = (
            assess_framework_availability(gap, gh, force_refresh=force_refresh)
        )
        cost = estimate_cost(gap, ollama, force_refresh=force_refresh)
        complexity = estimate_complexity(gap, ollama, force_refresh=force_refresh)
        maturity = estimate_maturity(gap, ollama, force_refresh=force_refresh)

        scores = {
            "dataset": dataset_score,
            "benchmark": benchmark_score,
            "framework": framework_score,
            "cost": cost.score,
            "complexity": complexity.score,
            "maturity": maturity.score,
        }
        overall_score = _overall(scores, normalized_weights)
        justification = justify_assessment(
            gap,
            ollama,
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
                    "config": {
                        "weights": normalized_weights,
                        "llm_model": ollama.model,
                        "prompt_version": ollama.prompt_version,
                    },
                    "llm_model": ollama.model,
                    "llm_raw": llm_raw,
                },
            )
        assessments.append(assessment)
    return assessments
