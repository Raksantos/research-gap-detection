from __future__ import annotations

from django.contrib.auth import get_user_model
from django.test import TestCase

from agents.tests._helpers import make_gateway
from evaluation.single_prompt import generate_single_prompt_gaps, rank_single_prompt
from gaps.models import Gap, GapDetectionJob
from ingestion.models import Document
from mapping.models import MappingJob
from projects.models import Project

User = get_user_model()


def _mapping_with_docs(n=3):
    owner = User.objects.create_user(username="o", password="x")
    project = Project.objects.create(owner=owner, name="P")
    docs = [
        Document.objects.create(
            source="arxiv", external_id=f"d{i}", title=f"T{i}", abstract=f"Abstract {i}"
        )
        for i in range(n)
    ]
    mapping_job = MappingJob.objects.create(
        project=project,
        status=MappingJob.Status.SUCCESS,
        document_filter={"document_ids": [d.id for d in docs]},
    )
    return project, mapping_job


class GenerateSinglePromptTests(TestCase):
    def test_creates_baseline_job_with_gaps(self):
        _, mapping_job = _mapping_with_docs()
        gw, _ = make_gateway(
            [
                {
                    "gaps": [
                        {"summary": "gap one", "rationale": "because"},
                        {"summary": "gap two", "rationale": "because"},
                        {"summary": "", "rationale": "skipped"},
                    ]
                }
            ]
        )
        job = generate_single_prompt_gaps(mapping_job.id, gateway=gw, max_gaps=12)
        self.assertEqual(job.stats["baseline"], "single_prompt")
        self.assertEqual(job.stats["gaps_created"], 2)
        gaps = Gap.objects.filter(job=job)
        self.assertEqual(gaps.count(), 2)
        self.assertTrue(all(g.type == Gap.Type.UNDEREXPLORED_TOPIC for g in gaps))

    def test_respects_max_gaps(self):
        _, mapping_job = _mapping_with_docs()
        gw, _ = make_gateway(
            [{"gaps": [{"summary": f"g{i}", "rationale": "r"} for i in range(5)]}]
        )
        job = generate_single_prompt_gaps(mapping_job.id, gateway=gw, max_gaps=2)
        self.assertEqual(Gap.objects.filter(job=job).count(), 2)


class RankSinglePromptTests(TestCase):
    def test_stores_ranking_scores(self):
        project, mapping_job = _mapping_with_docs()
        job = GapDetectionJob.objects.create(
            project=project,
            mapping_job=mapping_job,
            status=GapDetectionJob.Status.SUCCESS,
        )
        g1 = Gap.objects.create(job=job, type=Gap.Type.RARE_COMBINATION, summary="a")
        g2 = Gap.objects.create(job=job, type=Gap.Type.RARE_COMBINATION, summary="b")
        gw, _ = make_gateway(
            [{"ranking": [{"id": g1.id, "score": 0.9}, {"id": g2.id, "score": 0.2}]}]
        )
        scores = rank_single_prompt(job.id, gateway=gw)
        self.assertEqual(scores[str(g1.id)], 0.9)
        job.refresh_from_db()
        self.assertEqual(job.stats["single_agent_ranking"][str(g2.id)], 0.2)
