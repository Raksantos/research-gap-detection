from __future__ import annotations

from unittest.mock import patch

from django.test import TestCase, override_settings
from django.urls import reverse
from rest_framework.test import APIClient

from gaps.models import Gap, GapDetectionJob, GapEvidence
from gaps.tests.test_pipeline import FakeOllamaClient, _BaseRarePairFixture
from ingestion.models import Document
from mapping.models import Entity, MappingJob
from projects.testing import make_project


@override_settings(CELERY_TASK_ALWAYS_EAGER=True, CELERY_TASK_EAGER_PROPAGATES=True)
class RunGapDetectionEndpointTests(_BaseRarePairFixture):
    SUPPORT_DOC_ABSTRACT = "We leave BERT for NER for future work."

    def setUp(self):
        super().setUp()
        self.client = APIClient()
        self.client.force_authenticate(user=self.project.owner)

    def test_creates_job_and_enqueues_task(self):
        with patch("gaps.tasks._build_ollama", return_value=FakeOllamaClient()):
            resp = self.client.post(
                reverse("gaps-run"),
                {"mapping_job_id": self.mapping_job.id, "max_gaps": 10},
                format="json",
            )

        self.assertEqual(resp.status_code, 202)
        job_id = resp.data["job_id"]
        job = GapDetectionJob.objects.get(pk=job_id)
        self.assertEqual(job.status, GapDetectionJob.Status.SUCCESS)  # eager
        self.assertEqual(job.config, {"max_gaps": 10})

    def test_rejects_non_success_mapping_job(self):
        bad = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.PENDING
        )
        resp = self.client.post(
            reverse("gaps-run"),
            {"mapping_job_id": bad.id},
            format="json",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("must be 'success'", resp.data["detail"])

    def test_returns_404_when_mapping_job_missing(self):
        resp = self.client.post(
            reverse("gaps-run"),
            {"mapping_job_id": 9999},
            format="json",
        )
        self.assertEqual(resp.status_code, 404)

    def test_validates_request_body(self):
        resp = self.client.post(
            reverse("gaps-run"), {"mapping_job_id": 0}, format="json"
        )
        self.assertEqual(resp.status_code, 400)


class GapDetectionJobsEndpointTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.project = make_project()
        self.client.force_authenticate(user=self.project.owner)
        self.mapping_a = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        self.mapping_b = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        self.j1 = GapDetectionJob.objects.create(
            project=self.project,
            mapping_job=self.mapping_a,
            status=GapDetectionJob.Status.SUCCESS,
            stats={"documents": 10},
        )
        self.j2 = GapDetectionJob.objects.create(
            project=self.project,
            mapping_job=self.mapping_b,
            status=GapDetectionJob.Status.FAILED,
            error="boom",
        )

    def test_lists_jobs_newest_first(self):
        resp = self.client.get(reverse("gaps-jobs"), {"project_id": self.project.id})
        self.assertEqual(resp.status_code, 200)
        ids = [j["id"] for j in resp.data["jobs"]]
        self.assertEqual(ids, [self.j2.id, self.j1.id])

    def test_filters_by_status(self):
        resp = self.client.get(
            reverse("gaps-jobs"),
            {"project_id": self.project.id, "status": "success"},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["total"], 1)
        self.assertEqual(resp.data["jobs"][0]["id"], self.j1.id)

    def test_filters_by_mapping_job(self):
        resp = self.client.get(
            reverse("gaps-jobs"),
            {"project_id": self.project.id, "mapping_job_id": self.mapping_a.id},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["total"], 1)
        self.assertEqual(resp.data["jobs"][0]["id"], self.j1.id)

    def test_invalid_status_returns_400(self):
        resp = self.client.get(
            reverse("gaps-jobs"),
            {"project_id": self.project.id, "status": "weird"},
        )
        self.assertEqual(resp.status_code, 400)

    def test_detail_returns_full_payload(self):
        resp = self.client.get(reverse("gaps-job-detail", args=[self.j2.id]))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["id"], self.j2.id)
        self.assertEqual(resp.data["status"], "failed")
        self.assertEqual(resp.data["error"], "boom")

    def test_detail_unknown_returns_404(self):
        resp = self.client.get(reverse("gaps-job-detail", args=[9999]))
        self.assertEqual(resp.status_code, 404)


class GapDetailEndpointsTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.project = make_project()
        self.client.force_authenticate(user=self.project.owner)
        self.mapping = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        self.job = GapDetectionJob.objects.create(
            project=self.project,
            mapping_job=self.mapping,
            status=GapDetectionJob.Status.SUCCESS,
        )
        self.bert = Entity.objects.create(
            type=Entity.Type.METHOD, name="BERT", normalized_name="bert"
        )
        self.ner = Entity.objects.create(
            type=Entity.Type.TASK, name="NER", normalized_name="ner"
        )
        self.gap = Gap.objects.create(
            job=self.job,
            type=Gap.Type.FUTURE_WORK,
            entity_a=self.bert,
            entity_b=self.ner,
            rarity_score=0.91,
            support_count=1,
            summary="A gap.",
            rationale="Because reasons.",
        )
        self.doc = Document.objects.create(
            source="arxiv",
            external_id="X1",
            title="Some paper",
            doi="10.0/x1",
            url="https://example.com/x1",
        )
        GapEvidence.objects.create(
            gap=self.gap,
            document=self.doc,
            phrase_type=GapEvidence.PhraseType.FUTURE_WORK,
            quote="we leave BERT for NER for future work",
            llm_confidence=0.0,
        )

    def test_job_gaps_list_returns_gaps_with_entities(self):
        resp = self.client.get(reverse("gaps-job-gaps", args=[self.job.id]))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["total"], 1)
        item = resp.data["gaps"][0]
        self.assertEqual(item["id"], self.gap.id)
        self.assertEqual(item["entity_a"]["name"], "BERT")
        self.assertEqual(item["entity_b"]["name"], "NER")

    def test_job_gaps_filters_by_type(self):
        resp = self.client.get(
            reverse("gaps-job-gaps", args=[self.job.id]),
            {"type": "limitation"},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["total"], 0)

    def test_job_gaps_invalid_type_returns_400(self):
        resp = self.client.get(
            reverse("gaps-job-gaps", args=[self.job.id]), {"type": "bogus"}
        )
        self.assertEqual(resp.status_code, 400)

    def test_job_gaps_unknown_job_returns_404(self):
        resp = self.client.get(reverse("gaps-job-gaps", args=[9999]))
        self.assertEqual(resp.status_code, 404)

    def test_gap_detail_includes_evidence_with_doc_metadata(self):
        resp = self.client.get(reverse("gaps-gap-detail", args=[self.gap.id]))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["id"], self.gap.id)
        self.assertEqual(resp.data["summary"], "A gap.")
        self.assertEqual(resp.data["rationale"], "Because reasons.")
        self.assertEqual(len(resp.data["evidence"]), 1)
        ev = resp.data["evidence"][0]
        self.assertEqual(ev["document_id"], self.doc.id)
        self.assertEqual(ev["title"], "Some paper")
        self.assertEqual(ev["doi"], "10.0/x1")
        self.assertEqual(ev["url"], "https://example.com/x1")

    def test_gap_detail_unknown_returns_404(self):
        resp = self.client.get(reverse("gaps-gap-detail", args=[9999]))
        self.assertEqual(resp.status_code, 404)
