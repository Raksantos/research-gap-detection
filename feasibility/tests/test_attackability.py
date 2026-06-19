from __future__ import annotations

from django.test import TestCase

from feasibility.services.attackability import assess_attackability
from gaps.models import Gap, GapDetectionJob
from mapping.models import Entity, MappingJob
from projects.testing import make_project


class AttackabilityTests(TestCase):
    """Covers the deterministic feasible/attackable rule and its reasoning."""

    def setUp(self):
        """Create a gap grounded in a single known method entity."""
        self.project = make_project()
        self.mapping = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        self.job = GapDetectionJob.objects.create(
            project=self.project,
            mapping_job=self.mapping,
            status=GapDetectionJob.Status.SUCCESS,
        )
        self.method = Entity.objects.create(
            type=Entity.Type.METHOD, name="BERT", normalized_name="bert"
        )
        self.gap = Gap.objects.create(
            job=self.job,
            type=Gap.Type.RARE_COMBINATION,
            entity_a=self.method,
            summary="BERT gap",
        )

    def _assess(self, *, overall, complexity, datasets, frameworks):
        return assess_attackability(
            self.gap,
            scores={"overall": overall},
            complexity_tier=complexity,
            matched_datasets=datasets,
            matched_benchmarks=[],
            matched_frameworks=frameworks,
        )

    def test_attackable_when_all_constraints_met(self):
        """A high score with data, low complexity, and area grounding is attackable."""
        result = self._assess(
            overall=0.8,
            complexity="low",
            datasets=[{"name": "ds"}],
            frameworks=[{"name": "fw"}],
        )
        self.assertTrue(result.is_attackable)
        self.assertIn("methods", result.area_constraints)
        self.assertTrue(result.reasoning)

    def test_not_attackable_when_score_below_threshold(self):
        """A low overall score is not attackable."""
        result = self._assess(
            overall=0.2, complexity="low", datasets=[{"name": "ds"}], frameworks=[]
        )
        self.assertFalse(result.is_attackable)

    def test_not_attackable_without_data(self):
        """No dataset or benchmark means not attackable."""
        result = self._assess(overall=0.9, complexity="low", datasets=[], frameworks=[])
        self.assertFalse(result.is_attackable)

    def test_not_attackable_when_complexity_high(self):
        """High complexity blocks attackability."""
        result = self._assess(
            overall=0.9, complexity="high", datasets=[{"name": "ds"}], frameworks=[]
        )
        self.assertFalse(result.is_attackable)
