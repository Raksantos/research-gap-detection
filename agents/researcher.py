"""Researcher agent: deterministic, Chain-of-Thought feasibility investigation.

The researcher inspects what resources already exist to act on a gap by running
three availability checks (datasets, frameworks, benchmarks) in a fixed order.
Unlike a dynamic ReAct loop, the sequence is deterministic and reproducible; the
agent's chain of thought is the ordered, human-readable trace of the checks it
ran and what each returned, captured in ``reasoning_steps``.
"""

from __future__ import annotations

from typing import NamedTuple

from feasibility.services.benchmark_check import assess_benchmark_availability
from feasibility.services.common import gap_terms
from feasibility.services.dataset_check import assess_dataset_availability
from feasibility.services.external_clients import GitHubClient, HuggingFaceClient
from feasibility.services.framework_check import assess_framework_availability
from gaps.models import Gap


def _format_check(kind: str, score: float, matched: list[dict], failed: bool) -> str:
    """Render a single availability check as a reasoning-trace line.

    Args:
        kind: The resource kind checked (``dataset``/``benchmark``/``framework``).
        score: The availability score in ``[0, 1]``.
        matched: The matched resource dictionaries.
        failed: Whether the external lookup failed.

    Returns:
        A human-readable sentence describing the check and its outcome.
    """
    names = ", ".join(str(m.get("name")) for m in matched[:5] if m.get("name"))
    detail = names or "no matches"
    suffix = " (external lookup failed)" if failed else ""
    return f"Checked {kind} availability: score={score:.2f}; {detail}{suffix}."


class ResearchResult(NamedTuple):
    """Aggregated resource-availability outcome for a gap, with a reasoning trace."""

    dataset_score: float
    benchmark_score: float
    framework_score: float
    matched_datasets: list[dict]
    matched_benchmarks: list[dict]
    matched_frameworks: list[dict]
    external_lookup_failed: dict[str, bool]
    reasoning_steps: list[str]


class ResearcherAgent:
    """Investigates resource availability for a gap deterministically.

    The three checks always run, so the result is complete and reproducible for
    downstream feasibility scoring.
    """

    def __init__(
        self,
        *,
        hf: HuggingFaceClient | None = None,
        gh: GitHubClient | None = None,
    ) -> None:
        self.hf = hf or HuggingFaceClient()
        self.gh = gh or GitHubClient()

    def research_gap(self, gap: Gap, *, force_refresh: bool = False) -> ResearchResult:
        """Run all three availability checks and aggregate the outcome.

        Args:
            gap: The gap whose resource availability is investigated.
            force_refresh: When ``True``, bypass external-lookup caches.

        Returns:
            A :class:`ResearchResult` with per-dimension scores, matched
            resources, lookup-failure flags, and a CoT ``reasoning_steps`` trace.

        Raises:
            httpx.HTTPError: If an external client fails without graceful handling.
        """
        terms = gap_terms(gap)
        reasoning = [
            f"Identified gap terms: {', '.join(terms) if terms else '(none)'}."
        ]

        dataset_score, matched_datasets, dataset_failed = assess_dataset_availability(
            gap, self.hf, force_refresh=force_refresh
        )
        reasoning.append(
            _format_check("dataset", dataset_score, matched_datasets, dataset_failed)
        )

        benchmark_score, matched_benchmarks = assess_benchmark_availability(gap)
        reasoning.append(
            _format_check("benchmark", benchmark_score, matched_benchmarks, False)
        )

        framework_score, matched_frameworks, framework_failed = (
            assess_framework_availability(gap, self.gh, force_refresh=force_refresh)
        )
        reasoning.append(
            _format_check(
                "framework", framework_score, matched_frameworks, framework_failed
            )
        )

        reasoning.append(
            "Synthesized availability: "
            f"dataset={dataset_score:.2f}, benchmark={benchmark_score:.2f}, "
            f"framework={framework_score:.2f}."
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
            reasoning_steps=reasoning,
        )
