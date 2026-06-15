from __future__ import annotations

from unittest.mock import patch

from django.test import TestCase, override_settings

from ingestion.models import Document, ProjectDocument
from mapping.models import MappingJob
from mapping.services.cluster import ClusteringResult, TopicInfo
from mapping.tasks import _resolve_documents, run_mapping_job
from mapping.tests.test_cluster import FakeClusterer
from mapping.tests.test_embed import FakeEmbedder
from projects.testing import make_project


def _doc(i: int, title: str) -> Document:
    return Document.objects.create(
        source="arxiv", external_id=f"A{i}", title=title, abstract="abs"
    )


class ResolveDocumentsTests(TestCase):
    def setUp(self):
        self.project = make_project()
        self.by_source = {}
        for idx, src in enumerate(("openalex", "arxiv", "semantic_scholar")):
            doc = Document.objects.create(
                source=src, external_id=f"D{idx}", title=f"Paper {idx}"
            )
            ProjectDocument.objects.create(project=self.project, document=doc)
            self.by_source[src] = doc

    def _sources(self, document_filter) -> set[str]:
        docs = _resolve_documents(self.project.id, document_filter)
        return {d.source for d in docs}

    def test_filters_by_multiple_sources(self):
        self.assertEqual(
            self._sources({"sources": ["openalex", "arxiv"]}),
            {"openalex", "arxiv"},
        )

    def test_empty_sources_returns_all(self):
        self.assertEqual(
            self._sources({"sources": []}),
            {"openalex", "arxiv", "semantic_scholar"},
        )
        self.assertEqual(
            self._sources({}),
            {"openalex", "arxiv", "semantic_scholar"},
        )

    def test_legacy_single_source_still_filters(self):
        self.assertEqual(self._sources({"source": "arxiv"}), {"arxiv"})

    def test_filters_by_explicit_document_ids(self):
        targets = [self.by_source["openalex"].id, self.by_source["arxiv"].id]
        docs = _resolve_documents(self.project.id, {"document_ids": targets})
        self.assertEqual({d.id for d in docs}, set(targets))


@override_settings(CELERY_TASK_ALWAYS_EAGER=True, CELERY_TASK_EAGER_PROPAGATES=True)
class RunMappingJobTaskTests(TestCase):
    def setUp(self):
        self.project = make_project()
        self.docs = [
            _doc(0, "BERT on SQuAD"),
            _doc(1, "RAG and BERT"),
            _doc(2, "something else"),
        ]
        for doc in self.docs:
            ProjectDocument.objects.create(project=self.project, document=doc)
        self.clusterer = FakeClusterer(
            ClusteringResult(
                topic_per_doc=[0, 0, -1],
                topics={
                    0: TopicInfo(
                        topic_id=0,
                        label="0_bert",
                        keywords=["bert"],
                        size=2,
                    ),
                },
            )
        )

    def test_task_runs_pipeline_and_returns_stats(self):
        job = MappingJob.objects.create(
            project=self.project, document_filter={"source": "arxiv"}
        )

        with (
            patch(
                "mapping.tasks.SentenceTransformerEmbedder",
                return_value=FakeEmbedder(),
            ),
            patch(
                "mapping.tasks.BERTopicClusterer",
                return_value=self.clusterer,
            ),
        ):
            result = run_mapping_job.delay(job.id).get()

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["job_id"], job.id)
        self.assertEqual(result["stats"]["documents"], 3)
        self.assertEqual(result["stats"]["clusters"], 1)

        job.refresh_from_db()
        self.assertEqual(job.status, MappingJob.Status.SUCCESS)
        self.assertEqual(
            sorted(job.document_filter["document_ids"]),
            sorted(d.id for d in self.docs),
        )

    def test_task_fails_cleanly_when_no_documents_match(self):
        job = MappingJob.objects.create(
            project=self.project, document_filter={"source": "nonexistent"}
        )
        with (
            patch("mapping.tasks.SentenceTransformerEmbedder"),
            patch("mapping.tasks.BERTopicClusterer"),
            self.assertRaises(ValueError),
        ):
            run_mapping_job.delay(job.id).get()

        job.refresh_from_db()
        self.assertEqual(job.status, MappingJob.Status.FAILED)
        self.assertIn("no documents", job.error)
