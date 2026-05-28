from __future__ import annotations

from typing import NamedTuple

from feasibility.services.benchmark_check import assess_benchmark_availability
from feasibility.services.dataset_check import assess_dataset_availability
from feasibility.services.external_clients import GitHubClient, HuggingFaceClient
from feasibility.services.framework_check import assess_framework_availability
from gaps.models import Gap


class ResearchResult(NamedTuple):
    dataset_score: float
    benchmark_score: float
    framework_score: float
    matched_datasets: list[dict]
    matched_benchmarks: list[dict]
    matched_frameworks: list[dict]
    external_lookup_failed: dict[str, bool]


class ResearcherAgent:
    """Wraps external feasibility lookups as the Researcher node."""

    def __init__(
        self,
        *,
        hf: HuggingFaceClient | None = None,
        gh: GitHubClient | None = None,
    ) -> None:
        self.hf = hf or HuggingFaceClient()
        self.gh = gh or GitHubClient()

    def research_gap(
        self, gap: Gap, *, force_refresh: bool = False
    ) -> ResearchResult:
        dataset_score, matched_datasets, dataset_failed = (
            assess_dataset_availability(gap, self.hf, force_refresh=force_refresh)
        )
        benchmark_score, matched_benchmarks = assess_benchmark_availability(gap)
        framework_score, matched_frameworks, framework_failed = (
            assess_framework_availability(gap, self.gh, force_refresh=force_refresh)
        )
        return ResearchResult(
            dataset_score=dataset_score,
            benchmark_score=benchmark_score,
            framework_score=framework_score,
            matched_datasets=matched_datasets,
            matched_benchmarks=matched_benchmarks,
            matched_frameworks=matched_frameworks,
            external_lookup_failed={
                "huggingface": dataset_failed,
                "github": framework_failed,
            },
        )
