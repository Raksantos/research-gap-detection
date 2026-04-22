from __future__ import annotations

from unittest.mock import patch

from django.test import TestCase, override_settings
from django.urls import reverse
from rest_framework.test import APIClient

from ingestion.models import Document
from mapping.models import MappingJob
from mapping.services.cluster import ClusteringResult, TopicInfo
from mapping.tests.test_cluster import FakeClusterer
from mapping.tests.test_embed import FakeEmbedder


@override_settings(CELERY_TASK_ALWAYS_EAGER=True, CELERY_TASK_EAGER_PROPAGATES=True)
class RunMappingEndpointTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        for i in range(3):
            Document.objects.create(
                source="arxiv",
                external_id=f"A{i}",
                title=f"BERT paper {i}",
                abstract="retrieval",
            )

    def test_creates_job_and_enqueues_task(self):
        clusterer = FakeClusterer(
            ClusteringResult(
                topic_per_doc=[0, 0, 0],
                topics={
                    0: TopicInfo(
                        topic_id=0, label="0_bert", keywords=["bert"], size=3
                    )
                },
            )
        )
        with (
            patch(
                "mapping.tasks.SentenceTransformerEmbedder",
                return_value=FakeEmbedder(),
            ),
            patch("mapping.tasks.BERTopicClusterer", return_value=clusterer),
        ):
            resp = self.client.post(
                reverse("mapping-run"),
                {"source": "arxiv", "limit": 10},
                format="json",
            )

        self.assertEqual(resp.status_code, 202)
        job_id = resp.data["job_id"]
        self.assertIsNotNone(job_id)

        job = MappingJob.objects.get(pk=job_id)
        self.assertEqual(job.status, MappingJob.Status.SUCCESS)  # eager
        self.assertEqual(job.document_filter["source"], "arxiv")

    def test_validates_negative_limit(self):
        resp = self.client.post(
            reverse("mapping-run"), {"limit": 0}, format="json"
        )
        self.assertEqual(resp.status_code, 400)


class MappingJobsEndpointTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.j1 = MappingJob.objects.create(
            status=MappingJob.Status.SUCCESS, stats={"documents": 10}
        )
        self.j2 = MappingJob.objects.create(
            status=MappingJob.Status.FAILED, error="boom"
        )

    def test_lists_jobs_newest_first(self):
        resp = self.client.get(reverse("mapping-jobs"))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["total"], 2)
        ids = [j["id"] for j in resp.data["jobs"]]
        self.assertEqual(ids, [self.j2.id, self.j1.id])

    def test_filters_by_status(self):
        resp = self.client.get(reverse("mapping-jobs"), {"status": "success"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["total"], 1)
        self.assertEqual(resp.data["jobs"][0]["id"], self.j1.id)

    def test_invalid_status_returns_400(self):
        resp = self.client.get(reverse("mapping-jobs"), {"status": "weird"})
        self.assertEqual(resp.status_code, 400)

    def test_detail_returns_full_payload(self):
        resp = self.client.get(
            reverse("mapping-job-detail", args=[self.j2.id])
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["id"], self.j2.id)
        self.assertEqual(resp.data["status"], "failed")
        self.assertEqual(resp.data["error"], "boom")

    def test_detail_unknown_returns_404(self):
        resp = self.client.get(reverse("mapping-job-detail", args=[9999]))
        self.assertEqual(resp.status_code, 404)
