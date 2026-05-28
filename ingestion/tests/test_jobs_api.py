from __future__ import annotations

from unittest.mock import patch

from django.test import TestCase, override_settings
from django.urls import reverse
from rest_framework.test import APIClient

from ingestion.models import Document, IngestionJob, ProjectDocument
from ingestion.normalization import NormalizedDocument
from projects.testing import make_project


def _fake_docs() -> list[NormalizedDocument]:
    return [
        NormalizedDocument(
            source="openalex",
            external_id="https://openalex.org/W1",
            title="A Study of Research Gaps",
            abstract="A" * 200,
            authors=["Jane Doe"],
            year=2024,
            doi="10.1/xyz",
            keywords=["nlp"],
            url="https://openalex.org/W1",
        ),
    ]


def _fake_search(self, query, limit):  # noqa: ARG001
    return _fake_docs() if self.source_name == "openalex" else []


@override_settings(CELERY_TASK_ALWAYS_EAGER=True, CELERY_TASK_EAGER_PROPAGATES=True)
class RunIngestionEndpointTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.project = make_project()
        self.client.force_authenticate(user=self.project.owner)

    def test_creates_job_runs_eager_and_persists(self):
        with (
            patch(
                "ingestion.connectors.openalex.OpenAlexConnector.search",
                autospec=True,
                side_effect=_fake_search,
            ),
            patch(
                "ingestion.connectors.arxiv.ArxivConnector.search",
                autospec=True,
                side_effect=_fake_search,
            ),
            patch(
                "ingestion.connectors.semantic_scholar.SemanticScholarConnector.search",
                autospec=True,
                side_effect=_fake_search,
            ),
        ):
            resp = self.client.post(
                reverse("ingestion-run"),
                {"project_id": self.project.id, "query": "research gaps", "limit": 10},
                format="json",
            )

        self.assertEqual(resp.status_code, 202, resp.content)
        job_id = resp.data["job_id"]
        self.assertIsNotNone(job_id)

        job = IngestionJob.objects.get(pk=job_id)
        self.assertEqual(job.status, IngestionJob.Status.SUCCESS)  # eager
        self.assertEqual(job.result_count, 1)
        self.assertEqual(job.stats["persisted"], 1)

        doc = Document.objects.get(doi="10.1/xyz")
        self.assertEqual(list(doc.projects.all()), [self.project])
        link = ProjectDocument.objects.get(project=self.project, document=doc)
        self.assertEqual(link.added_via_job_id, job_id)

    def test_validates_empty_query(self):
        resp = self.client.post(
            reverse("ingestion-run"),
            {"project_id": self.project.id, "query": ""},
            format="json",
        )
        self.assertEqual(resp.status_code, 400)


class IngestionJobsEndpointTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.project = make_project()
        self.client.force_authenticate(user=self.project.owner)
        self.j1 = IngestionJob.objects.create(
            project=self.project,
            query="a",
            status=IngestionJob.Status.SUCCESS,
            stats={"persisted": 5},
            result_count=5,
        )
        self.j2 = IngestionJob.objects.create(
            project=self.project,
            query="b",
            status=IngestionJob.Status.FAILED,
            error="boom",
        )

    def test_lists_jobs_newest_first(self):
        resp = self.client.get(
            reverse("ingestion-jobs"), {"project_id": self.project.id}
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["total"], 2)
        ids = [j["id"] for j in resp.data["jobs"]]
        self.assertEqual(ids, [self.j2.id, self.j1.id])

    def test_filters_by_status(self):
        resp = self.client.get(
            reverse("ingestion-jobs"),
            {"project_id": self.project.id, "status": "success"},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["total"], 1)
        self.assertEqual(resp.data["jobs"][0]["id"], self.j1.id)

    def test_invalid_status_returns_400(self):
        resp = self.client.get(
            reverse("ingestion-jobs"),
            {"project_id": self.project.id, "status": "weird"},
        )
        self.assertEqual(resp.status_code, 400)

    def test_detail_returns_full_payload(self):
        resp = self.client.get(reverse("ingestion-job-detail", args=[self.j2.id]))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["id"], self.j2.id)
        self.assertEqual(resp.data["status"], "failed")
        self.assertEqual(resp.data["error"], "boom")

    def test_detail_unknown_returns_404(self):
        resp = self.client.get(reverse("ingestion-job-detail", args=[9999]))
        self.assertEqual(resp.status_code, 404)

    def test_other_users_job_is_404(self):
        other = make_project()
        foreign = IngestionJob.objects.create(
            project=other, query="x", status=IngestionJob.Status.SUCCESS
        )
        resp = self.client.get(reverse("ingestion-job-detail", args=[foreign.id]))
        self.assertEqual(resp.status_code, 404)
