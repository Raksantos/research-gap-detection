from __future__ import annotations

from django.contrib.auth import get_user_model
from django.test import TestCase

from agents.tests._helpers import make_gateway
from evaluation.judge import (
    JUDGE_USERNAME,
    judge_gap,
    judge_job,
    judge_model,
    judgement_summary,
)
from evaluation.models import ExpertLabel
from gaps.models import Gap, GapDetectionJob
from mapping.models import MappingJob
from projects.models import Project

User = get_user_model()


def _job():
    owner = User.objects.create_user(username="o", password="x")
    project = Project.objects.create(owner=owner, name="P")
    mapping_job = MappingJob.objects.create(
        project=project, status=MappingJob.Status.SUCCESS
    )
    return GapDetectionJob.objects.create(
        project=project, mapping_job=mapping_job, status=GapDetectionJob.Status.SUCCESS
    )


class JudgeGapTests(TestCase):
    def test_clamps_relevance(self):
        job = _job()
        gap = Gap.objects.create(job=job, type=Gap.Type.RARE_COMBINATION, summary="s")
        gw, _ = make_gateway([{"relevance": 9, "is_plausible": True, "is_novel": True}])
        verdict = judge_gap(gap, gw)
        self.assertEqual(verdict["relevance"], 5)
        self.assertTrue(verdict["is_plausible"])

    def test_invalid_relevance_defaults_to_3(self):
        job = _job()
        gap = Gap.objects.create(job=job, type=Gap.Type.RARE_COMBINATION, summary="s")
        gw, _ = make_gateway([{"relevance": "bad"}])
        self.assertEqual(judge_gap(gap, gw)["relevance"], 3)

    def test_judge_model_defaults_to_none(self):
        self.assertIsNone(judge_model())


class JudgeJobTests(TestCase):
    def test_persists_labels_and_summary(self):
        job = _job()
        Gap.objects.create(job=job, type=Gap.Type.RARE_COMBINATION, summary="a")
        Gap.objects.create(job=job, type=Gap.Type.RARE_COMBINATION, summary="b")
        gw, _ = make_gateway(
            [
                {"relevance": 5, "is_plausible": True, "is_novel": True},
                {"relevance": 2, "is_plausible": False, "is_trivial": True},
            ]
        )
        result = judge_job(job.id, gateway=gw)
        self.assertEqual(result["judged"], 2)
        self.assertTrue(User.objects.filter(username=JUDGE_USERNAME).exists())
        self.assertEqual(ExpertLabel.objects.filter(gap__job=job).count(), 2)
        summary = judgement_summary(job.id)
        self.assertEqual(summary["n"], 2)
        self.assertAlmostEqual(summary["mean_relevance"], 3.5)
        self.assertAlmostEqual(summary["useful_frac"], 0.5)

    def test_summary_empty_when_no_labels(self):
        job = _job()
        self.assertEqual(judgement_summary(job.id)["n"], 0)
