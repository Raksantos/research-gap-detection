from __future__ import annotations

from typing import Any

from django.test import TestCase

from feasibility.services.complexity_estimator import estimate_complexity
from feasibility.services.cost_estimator import estimate_cost
from feasibility.services.llm_justifier import justify_assessment
from feasibility.services.maturity_estimator import estimate_maturity
from gaps.models import Gap, GapDetectionJob
from gaps.services.llm_client import OllamaClient
from mapping.models import Entity, MappingJob
from projects.testing import make_project


class _ScriptedOllama(OllamaClient):
    """OllamaClient stub whose chat_json returns canned dicts and records calls.

    `responses_by_kind` lets each estimator be asked separately. `cached`
    is the value returned in the second tuple slot.
    """

    def __init__(
        self,
        *,
        responses_by_kind: dict[str, dict[str, Any]] | None = None,
        cached: bool = False,
    ):
        self.model = "fake"
        self.base_url = "http://fake"
        self.prompt_version = "feasibility-test"
        self._responses = responses_by_kind or {}
        self._cached = cached
        self.calls: list[tuple[str, bool]] = []  # (kind, force_refresh)

    def chat_json(
        self,
        *,
        kind: str,
        system: str,
        user: str,
        force_refresh: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        self.calls.append((kind, force_refresh))
        payload = self._responses.get(kind, {})
        return payload, self._cached


class _GapFixture(TestCase):
    def setUp(self):
        self.project = make_project()
        self.mapping = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        self.detection_job = GapDetectionJob.objects.create(
            project=self.project,
            mapping_job=self.mapping,
            status=GapDetectionJob.Status.SUCCESS,
        )
        self.bert = Entity.objects.create(
            type=Entity.Type.METHOD, name="BERT", normalized_name="bert"
        )
        self.gap = Gap.objects.create(
            job=self.detection_job,
            type=Gap.Type.RARE_COMBINATION,
            entity_a=self.bert,
            rarity_score=0.5,
            summary="A summary",
            rationale="A rationale",
        )


class CostEstimatorTests(_GapFixture):
    def test_low_tier_maps_to_one(self):
        ollama = _ScriptedOllama(
            responses_by_kind={
                "feasibility-cost": {"tier": "low", "rationale": "cheap"},
            }
        )
        result = estimate_cost(self.gap, ollama)
        self.assertEqual(result.tier, "low")
        self.assertEqual(result.score, 1.0)
        self.assertEqual(result.rationale, "cheap")

    def test_med_tier_maps_to_half(self):
        ollama = _ScriptedOllama(
            responses_by_kind={
                "feasibility-cost": {"tier": "med", "rationale": "ok"},
            }
        )
        result = estimate_cost(self.gap, ollama)
        self.assertEqual(result.tier, "med")
        self.assertEqual(result.score, 0.5)

    def test_high_tier_maps_to_one_tenth(self):
        ollama = _ScriptedOllama(
            responses_by_kind={
                "feasibility-cost": {"tier": "high", "rationale": "expensive"},
            }
        )
        result = estimate_cost(self.gap, ollama)
        self.assertEqual(result.tier, "high")
        self.assertAlmostEqual(result.score, 0.1)

    def test_invalid_tier_falls_back_to_med(self):
        ollama = _ScriptedOllama(
            responses_by_kind={
                "feasibility-cost": {"tier": "extreme", "rationale": "?"},
            }
        )
        result = estimate_cost(self.gap, ollama)
        self.assertEqual(result.tier, "med")
        self.assertEqual(result.score, 0.5)

    def test_force_refresh_is_propagated(self):
        ollama = _ScriptedOllama(
            responses_by_kind={
                "feasibility-cost": {"tier": "low", "rationale": "cheap"},
            }
        )
        estimate_cost(self.gap, ollama, force_refresh=True)
        self.assertEqual(ollama.calls, [("feasibility-cost", True)])


class ComplexityEstimatorTests(_GapFixture):
    def test_tier_mapping(self):
        for tier, expected in (("low", 1.0), ("med", 0.5), ("high", 0.1)):
            ollama = _ScriptedOllama(
                responses_by_kind={
                    "feasibility-complexity": {"tier": tier, "rationale": "x"},
                }
            )
            result = estimate_complexity(self.gap, ollama)
            self.assertEqual(result.tier, tier)
            self.assertAlmostEqual(result.score, expected)

    def test_force_refresh_is_propagated(self):
        ollama = _ScriptedOllama(
            responses_by_kind={
                "feasibility-complexity": {"tier": "low", "rationale": "x"},
            }
        )
        estimate_complexity(self.gap, ollama, force_refresh=True)
        self.assertEqual(ollama.calls, [("feasibility-complexity", True)])


class MaturityEstimatorTests(_GapFixture):
    def test_tier_mapping(self):
        for tier, expected in (("low", 1.0), ("med", 0.5), ("high", 0.1)):
            ollama = _ScriptedOllama(
                responses_by_kind={
                    "feasibility-maturity": {"tier": tier, "rationale": "x"},
                }
            )
            result = estimate_maturity(self.gap, ollama)
            self.assertEqual(result.tier, tier)
            self.assertAlmostEqual(result.score, expected)

    def test_unknown_tier_defaults_to_med(self):
        ollama = _ScriptedOllama(
            responses_by_kind={
                "feasibility-maturity": {"tier": "bogus", "rationale": "x"},
            }
        )
        result = estimate_maturity(self.gap, ollama)
        self.assertEqual(result.tier, "med")
        self.assertAlmostEqual(result.score, 0.5)


class JustifierTests(_GapFixture):
    def test_returns_paragraph(self):
        ollama = _ScriptedOllama(
            responses_by_kind={
                "feasibility-justification": {
                    "justification": "Paragraph explaining the score.",
                },
            }
        )
        result = justify_assessment(
            self.gap,
            ollama,
            scores={
                "dataset": 1.0,
                "benchmark": 0.5,
                "framework": 1.0,
                "cost": 0.5,
                "complexity": 0.5,
                "overall": 0.7,
            },
            matched_datasets=[{"name": "SQuAD"}],
            matched_benchmarks=[{"name": "SQuAD/F1"}],
            matched_frameworks=[{"name": "Transformers"}],
            cost_tier="med",
            complexity_tier="med",
        )
        self.assertEqual(result.justification, "Paragraph explaining the score.")
        self.assertFalse(result.cached)

    def test_force_refresh_is_propagated(self):
        ollama = _ScriptedOllama(
            responses_by_kind={
                "feasibility-justification": {"justification": "p"},
            }
        )
        justify_assessment(
            self.gap,
            ollama,
            scores={
                "dataset": 0.0,
                "benchmark": 0.0,
                "framework": 0.0,
                "cost": 0.0,
                "complexity": 0.0,
                "overall": 0.0,
            },
            matched_datasets=[],
            matched_benchmarks=[],
            matched_frameworks=[],
            cost_tier="low",
            complexity_tier="low",
            force_refresh=True,
        )
        self.assertEqual(ollama.calls, [("feasibility-justification", True)])

    def test_missing_justification_field_falls_back_to_empty(self):
        ollama = _ScriptedOllama(responses_by_kind={"feasibility-justification": {}})
        result = justify_assessment(
            self.gap,
            ollama,
            scores={
                "dataset": 0.0,
                "benchmark": 0.0,
                "framework": 0.0,
                "cost": 0.0,
                "complexity": 0.0,
                "overall": 0.0,
            },
            matched_datasets=[],
            matched_benchmarks=[],
            matched_frameworks=[],
            cost_tier="low",
            complexity_tier="low",
        )
        self.assertEqual(result.justification, "")
