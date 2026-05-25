from __future__ import annotations

from collections.abc import Sequence

from django.test import TestCase
from django.urls import reverse
from rest_framework.test import APIClient

from ingestion.models import Document
from mapping.models import (
    Cluster,
    DocumentCluster,
    DocumentEmbedding,
    MappingJob,
)
from mapping.services.cluster import (
    ClusteringResult,
    TopicInfo,
    cluster_documents,
)
from projects.testing import make_project


class FakeClusterer:
    def __init__(self, result: ClusteringResult) -> None:
        self.result = result
        self.calls: list[tuple[list[str], list[list[float]]]] = []

    def fit(
        self,
        texts: Sequence[str],
        embeddings: Sequence[Sequence[float]],
    ) -> ClusteringResult:
        self.calls.append((list(texts), [list(v) for v in embeddings]))
        return self.result


def _make_doc(i: int) -> Document:
    doc = Document.objects.create(
        source="openalex",
        external_id=f"W{i}",
        title=f"Paper {i}",
        abstract=f"Abstract {i}",
    )
    DocumentEmbedding.objects.create(
        document=doc, model_name="fake", dim=3, vector=[float(i)] * 3
    )
    return doc


class ClusterServiceTests(TestCase):
    def setUp(self):
        self.project = make_project()

    def test_persists_clusters_memberships_and_stats(self):
        docs = [_make_doc(i) for i in range(4)]
        result = ClusteringResult(
            topic_per_doc=[0, 0, 1, -1],
            topics={
                0: TopicInfo(
                    topic_id=0,
                    label="0_retrieval_augmented",
                    keywords=["retrieval", "augmented"],
                    size=2,
                ),
                1: TopicInfo(
                    topic_id=1,
                    label="1_transformer",
                    keywords=["transformer"],
                    size=1,
                ),
            },
        )
        job = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.RUNNING
        )
        clusters = cluster_documents(job, docs, FakeClusterer(result))

        self.assertEqual(len(clusters), 2)
        self.assertEqual(Cluster.objects.filter(job=job).count(), 2)
        self.assertEqual(DocumentCluster.objects.count(), 3)  # noise skipped

        job.refresh_from_db()
        self.assertEqual(job.status, MappingJob.Status.RUNNING)
        self.assertIsNone(job.finished_at)
        self.assertEqual(job.stats["clusters"], 2)
        self.assertEqual(job.stats["clustered_documents"], 3)
        self.assertEqual(job.stats["noise_documents"], 1)

    def test_raises_if_embedding_missing(self):
        doc_with = _make_doc(0)
        doc_without = Document.objects.create(
            source="arxiv", external_id="A1", title="no emb"
        )
        job = MappingJob.objects.create(project=self.project)
        with self.assertRaises(ValueError):
            cluster_documents(
                job,
                [doc_with, doc_without],
                FakeClusterer(ClusteringResult(topic_per_doc=[0, 0])),
            )

    def test_raises_if_clusterer_returns_wrong_length(self):
        docs = [_make_doc(i) for i in range(2)]
        job = MappingJob.objects.create(project=self.project)
        bad = FakeClusterer(ClusteringResult(topic_per_doc=[0]))
        with self.assertRaises(RuntimeError):
            cluster_documents(job, docs, bad)


class TopicsEndpointTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.project = make_project()
        self.client.force_authenticate(user=self.project.owner)

    def test_returns_latest_successful_job_by_default(self):
        old = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        Cluster.objects.create(job=old, label="old", keywords=["a"], size=1)

        new = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        Cluster.objects.create(job=new, label="new_big", keywords=["x"], size=5)
        Cluster.objects.create(job=new, label="new_small", keywords=["y"], size=2)

        from django.utils import timezone

        new.finished_at = timezone.now()
        new.save(update_fields=["finished_at"])

        resp = self.client.get(
            reverse("mapping-topics"), {"project_id": self.project.id}
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["job_id"], new.id)
        labels = [t["label"] for t in resp.data["topics"]]
        self.assertEqual(labels, ["new_big", "new_small"])  # ordered by -size

    def test_returns_404_when_no_jobs(self):
        resp = self.client.get(
            reverse("mapping-topics"), {"project_id": self.project.id}
        )
        self.assertEqual(resp.status_code, 404)

    def test_supports_explicit_job_id(self):
        job = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.RUNNING
        )
        Cluster.objects.create(job=job, label="running", keywords=[], size=0)
        resp = self.client.get(
            reverse("mapping-topics"),
            {"project_id": self.project.id, "job_id": job.id},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["job_id"], job.id)
        self.assertEqual(resp.data["job_status"], "running")

    def test_unknown_job_id_returns_404(self):
        resp = self.client.get(
            reverse("mapping-topics"),
            {"project_id": self.project.id, "job_id": 9999},
        )
        self.assertEqual(resp.status_code, 404)
