from __future__ import annotations

from typing import Any, NamedTuple

from langgraph.errors import GraphRecursionError
from langgraph.prebuilt import create_react_agent

from feasibility.services.benchmark_check import assess_benchmark_availability
from feasibility.services.common import gap_terms
from feasibility.services.dataset_check import assess_dataset_availability
from feasibility.services.external_clients import GitHubClient, HuggingFaceClient
from feasibility.services.framework_check import assess_framework_availability
from gaps.models import Gap

from agents.llm import LLMGateway
from agents.tools import ToolRegistry


RESEARCHER_SYSTEM = """You are a research-feasibility investigator. Given a research gap,
determine what resources already exist to act on it by calling the availability tools:
- check_dataset_availability — public datasets
- check_framework_availability — open-source frameworks / repos
- check_benchmark_availability — evaluation benchmarks
Call the tools relevant to the gap, then briefly summarize what you found."""


class ResearchResult(NamedTuple):
    dataset_score: float
    benchmark_score: float
    framework_score: float
    matched_datasets: list[dict]
    matched_benchmarks: list[dict]
    matched_frameworks: list[dict]
    external_lookup_failed: dict[str, bool]


class ResearcherAgent:
    """Investigates resource availability for a gap.

    Two modes share the same gap-aware availability checks:
    - ``research_gap``: deterministic, always runs all three checks (reliable;
      used by the orchestration graphs).
    - ``investigate_gap``: tool-using ReAct agent that *decides* which checks to
      run, then aggregates their structured outputs. Un-called checks fall back
      to running deterministically so the result stays complete for downstream.
    """

    def __init__(
        self,
        *,
        hf: HuggingFaceClient | None = None,
        gh: GitHubClient | None = None,
        gateway: LLMGateway | None = None,
        chat_model: Any | None = None,
    ) -> None:
        self.hf = hf or HuggingFaceClient()
        self.gh = gh or GitHubClient()
        self.gateway = gateway or LLMGateway()
        self._chat_model = chat_model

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

    def investigate_gap(
        self, gap: Gap, *, force_refresh: bool = False, fallback: bool = True
    ) -> ResearchResult:
        sink: dict[str, tuple] = {}
        tools = self._build_tools(gap, sink, force_refresh=force_refresh)
        graph = create_react_agent(
            self._model(), tools.as_list(), prompt=RESEARCHER_SYSTEM
        )
        user = (
            "Investigate the resource availability for this research gap.\n"
            f"Summary: {gap.summary or ''}\n"
            f"Terms: {', '.join(gap_terms(gap))}\n"
            "Call the availability tools you judge relevant."
        )
        try:
            graph.invoke(
                {"messages": [{"role": "user", "content": user}]},
                config={"recursion_limit": 12},
            )
        except GraphRecursionError:
            pass

        if fallback:
            self._fill_missing(gap, sink, force_refresh=force_refresh)
        return self._aggregate(sink)

    def _model(self) -> Any:
        if self._chat_model is None:
            self._chat_model = self.gateway.build_agent_chat_model()
        return self._chat_model

    def _build_tools(
        self, gap: Gap, sink: dict[str, tuple], *, force_refresh: bool
    ) -> ToolRegistry:
        def check_dataset_availability() -> str:
            """Check whether public datasets exist for this research gap."""
            score, matched, failed = assess_dataset_availability(
                gap, self.hf, force_refresh=force_refresh
            )
            sink["dataset"] = (score, matched, failed)
            names = [m.get("name") for m in matched][:5]
            return f"dataset_score={score}; matched={names}"

        def check_framework_availability() -> str:
            """Check whether open-source frameworks or repos exist for this gap."""
            score, matched, failed = assess_framework_availability(
                gap, self.gh, force_refresh=force_refresh
            )
            sink["framework"] = (score, matched, failed)
            names = [m.get("name") for m in matched][:5]
            return f"framework_score={score}; matched={names}"

        def check_benchmark_availability() -> str:
            """Check whether evaluation benchmarks exist for this gap."""
            score, matched = assess_benchmark_availability(gap)
            sink["benchmark"] = (score, matched, False)
            names = [m.get("name") for m in matched][:5]
            return f"benchmark_score={score}; matched={names}"

        registry = ToolRegistry()
        registry.add_function(check_dataset_availability)
        registry.add_function(check_framework_availability)
        registry.add_function(check_benchmark_availability)
        return registry

    def _fill_missing(
        self, gap: Gap, sink: dict[str, tuple], *, force_refresh: bool
    ) -> None:
        if "dataset" not in sink:
            sink["dataset"] = assess_dataset_availability(
                gap, self.hf, force_refresh=force_refresh
            )
        if "framework" not in sink:
            sink["framework"] = assess_framework_availability(
                gap, self.gh, force_refresh=force_refresh
            )
        if "benchmark" not in sink:
            score, matched = assess_benchmark_availability(gap)
            sink["benchmark"] = (score, matched, False)

    @staticmethod
    def _aggregate(sink: dict[str, tuple]) -> ResearchResult:
        ds_score, ds_matched, ds_failed = sink.get("dataset", (0.0, [], False))
        fw_score, fw_matched, fw_failed = sink.get("framework", (0.0, [], False))
        bm_score, bm_matched, _ = sink.get("benchmark", (0.0, [], False))
        return ResearchResult(
            dataset_score=ds_score,
            benchmark_score=bm_score,
            framework_score=fw_score,
            matched_datasets=ds_matched,
            matched_benchmarks=bm_matched,
            matched_frameworks=fw_matched,
            external_lookup_failed={
                "huggingface": ds_failed,
                "github": fw_failed,
            },
        )
