from __future__ import annotations

from django.test import TestCase

from agents.prioritizer import PrioritizerAgent
from feasibility.models import FeasibilityAssessment
from gaps.models import Gap, GapDetectionJob
from mapping.models import MappingJob
from projects.testing import make_project


class PrioritizerAgentTests(TestCase):
    def setUp(self):
        self.project = make_project()
        self.mapping = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        self.job = GapDetectionJob.objects.create(
            project=self.project,
            mapping_job=self.mapping,
            status=GapDetectionJob.Status.SUCCESS,
        )

    def _gap(
        self, *, rarity_score: float, support_count: int, overall_score: float
    ) -> Gap:
        gap = Gap.objects.create(
            job=self.job,
            type=Gap.Type.RARE_COMBINATION,
            rarity_score=rarity_score,
            support_count=support_count,
            summary="gap",
        )
        FeasibilityAssessment.objects.create(
            gap=gap,
            dataset_score=overall_score,
            benchmark_score=overall_score,
            framework_score=overall_score,
            cost_score=overall_score,
            complexity_score=overall_score,
            overall_score=overall_score,
            cost_tier=FeasibilityAssessment.Tier.LOW,
            complexity_tier=FeasibilityAssessment.Tier.MED,
            llm_model="fake",
        )
        return gap

    def test_ranks_and_persists_priority_rank(self):
        lower = self._gap(rarity_score=0.9, support_count=1, overall_score=0.2)
        higher = self._gap(rarity_score=0.7, support_count=5, overall_score=0.9)

        items = PrioritizerAgent().rank_job(self.job)

        self.assertEqual([item.gap_id for item in items], [higher.id, lower.id])
        higher.refresh_from_db()
        lower.refresh_from_db()
        self.assertEqual(higher.priority_rank, 1)
        self.assertEqual(lower.priority_rank, 2)
        self.assertIn("overall=0.90", items[0].rationale)

    def test_top_n_limits_output(self):
        best = self._gap(rarity_score=0.8, support_count=5, overall_score=0.8)
        self._gap(rarity_score=0.1, support_count=1, overall_score=0.1)

        items = PrioritizerAgent().rank_job(self.job, top_n=1, persist=False)

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].gap_id, best.id)
