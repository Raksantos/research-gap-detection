from __future__ import annotations

from collections.abc import Sequence

from django.test import TestCase

from ingestion.models import Document
from mapping.models import (
    Cluster,
    CoOccurrence,
    DocumentCluster,
    DocumentEmbedding,
    Entity,
    MappingJob,
)
from mapping.services.cluster import ClusteringResult, TopicInfo
from mapping.services.extract import EntityMatcher
from mapping.services.pipeline import run_mapping_pipeline
from mapping.tests.test_cluster import FakeClusterer
from mapping.tests.test_embed import FakeEmbedder
from projects.testing import make_project


DICTIONARIES = {
    "method": {"BERT": ["BERT"], "RAG": ["RAG"]},
    "dataset": {"SQuAD": ["SQuAD"]},
    "task": {},
    "metric": {},
}


def _doc(i: int, title: str, abstract: str = "") -> Document:
    return Document.objects.create(
        source="arxiv",
        external_id=f"A{i}",
        title=title,
        abstract=abstract,
    )


class RunMappingPipelineTests(TestCase):
    def setUp(self):
        self.project = make_project()
        self.docs = [
            _doc(0, "BERT for QA on SQuAD", "retrieval using RAG"),
            _doc(1, "RAG improves BERT"),
            _doc(2, "Paper without dictionary terms"),
        ]
        self.matcher = EntityMatcher(DICTIONARIES)
        self.embedder = FakeEmbedder()
        self.clusterer = FakeClusterer(
            ClusteringResult(
                topic_per_doc=[0, 0, -1],
                topics={
                    0: TopicInfo(
                        topic_id=0,
                        label="0_bert_rag",
                        keywords=["bert", "rag"],
                        size=2,
                    ),
                },
            )
        )

    def test_happy_path_consolidates_stats_and_marks_success(self):
        job = MappingJob.objects.create(project=self.project)
        run_mapping_pipeline(
            job, self.docs, self.embedder, self.clusterer, matcher=self.matcher
        )

        job.refresh_from_db()
        self.assertEqual(job.status, MappingJob.Status.SUCCESS)
        self.assertIsNotNone(job.finished_at)
        self.assertEqual(job.error, "")

        self.assertEqual(job.stats["documents"], 3)
        self.assertEqual(job.stats["embedded"], 3)
        self.assertEqual(job.stats["clusters"], 1)
        self.assertEqual(job.stats["clustered_documents"], 2)
        self.assertEqual(job.stats["noise_documents"], 1)
        self.assertEqual(job.stats["entities_new"], 3)  # BERT, RAG, SQuAD
        self.assertGreaterEqual(job.stats["links_new"], 4)
        self.assertEqual(job.stats["cooccurrence_edges"], 3)

        self.assertEqual(
            sorted(job.document_filter["document_ids"]),
            sorted(d.id for d in self.docs),
        )

        self.assertEqual(DocumentEmbedding.objects.count(), 3)
        self.assertEqual(Cluster.objects.filter(job=job).count(), 1)
        self.assertEqual(DocumentCluster.objects.count(), 2)
        self.assertEqual(Entity.objects.count(), 3)
        self.assertEqual(CoOccurrence.objects.filter(job=job).count(), 3)

    def test_skips_already_embedded_documents(self):
        DocumentEmbedding.objects.create(
            document=self.docs[0], model_name="prior", dim=4, vector=[0.1] * 4
        )
        job = MappingJob.objects.create(project=self.project)
        run_mapping_pipeline(
            job, self.docs, self.embedder, self.clusterer, matcher=self.matcher
        )

        job.refresh_from_db()
        self.assertEqual(job.stats["embedded"], 2)
        prior = DocumentEmbedding.objects.get(document=self.docs[0])
        self.assertEqual(prior.model_name, "prior")

    def test_failure_in_middle_stage_marks_job_failed(self):
        class BoomClusterer:
            def fit(
                self,
                texts: Sequence[str],
                embeddings: Sequence[Sequence[float]],
            ) -> ClusteringResult:
                raise RuntimeError("clusterer exploded")

        job = MappingJob.objects.create(project=self.project)
        with self.assertRaises(RuntimeError):
            run_mapping_pipeline(
                job,
                self.docs,
                self.embedder,
                BoomClusterer(),
                matcher=self.matcher,
            )

        job.refresh_from_db()
        self.assertEqual(job.status, MappingJob.Status.FAILED)
        self.assertIn("clusterer exploded", job.error)
        self.assertIsNotNone(job.finished_at)
        # embedding still happened before failure
        self.assertEqual(job.stats["embedded"], 3)
        # no clusters/cooccurrences persisted
        self.assertEqual(Cluster.objects.filter(job=job).count(), 0)
        self.assertEqual(CoOccurrence.objects.filter(job=job).count(), 0)

    def test_raises_on_empty_input(self):
        job = MappingJob.objects.create(project=self.project)
        with self.assertRaises(ValueError):
            run_mapping_pipeline(job, [], self.embedder, self.clusterer)
