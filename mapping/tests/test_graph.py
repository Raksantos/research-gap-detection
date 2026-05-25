from __future__ import annotations

from django.test import TestCase
from django.urls import reverse
from django.utils import timezone
from rest_framework.test import APIClient

from ingestion.models import Document
from mapping.models import CoOccurrence, DocumentEntity, Entity, MappingJob
from mapping.services.graph import build_cooccurrences
from projects.testing import make_project


def _entity(name: str, type_: str = Entity.Type.METHOD) -> Entity:
    return Entity.objects.create(type=type_, name=name, normalized_name=name.lower())


def _doc(i: int) -> Document:
    return Document.objects.create(
        source="openalex", external_id=f"W{i}", title=f"Paper {i}"
    )


class BuildCooccurrencesTests(TestCase):
    def setUp(self):
        self.project = make_project()
        self.bert = _entity("BERT")
        self.rag = _entity("RAG")
        self.squad = _entity("SQuAD", Entity.Type.DATASET)
        self.docs = [_doc(i) for i in range(3)]
        # doc0: BERT + RAG + SQuAD
        # doc1: BERT + RAG
        # doc2: BERT
        for e in (self.bert, self.rag, self.squad):
            DocumentEntity.objects.create(document=self.docs[0], entity=e)
        for e in (self.bert, self.rag):
            DocumentEntity.objects.create(document=self.docs[1], entity=e)
        DocumentEntity.objects.create(document=self.docs[2], entity=self.bert)

    def test_counts_pairs_and_persists_edges(self):
        job = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.RUNNING
        )
        count = build_cooccurrences(job, self.docs)

        # doc0: (bert,rag), (bert,squad), (rag,squad) → 3 pairs
        # doc1: (bert,rag) → 1 pair (adds weight)
        # doc2: solo → 0 pairs
        # unique edges: (bert,rag)=2, (bert,squad)=1, (rag,squad)=1
        self.assertEqual(count, 3)
        self.assertEqual(CoOccurrence.objects.filter(job=job).count(), 3)

        bert_rag = CoOccurrence.objects.get(
            job=job, entity_a=self.bert, entity_b=self.rag
        )
        self.assertEqual(bert_rag.weight, 2)

    def test_edges_are_ordered_by_entity_id(self):
        job = MappingJob.objects.create(project=self.project)
        build_cooccurrences(job, self.docs)
        for edge in CoOccurrence.objects.filter(job=job):
            self.assertLess(edge.entity_a_id, edge.entity_b_id)

    def test_writes_stats_without_finalizing_job(self):
        job = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.RUNNING
        )
        build_cooccurrences(job, self.docs)
        job.refresh_from_db()
        self.assertEqual(job.status, MappingJob.Status.RUNNING)
        self.assertEqual(job.stats["cooccurrence_edges"], 3)
        self.assertEqual(job.stats["cooccurrence_documents"], 2)
        self.assertIsNone(job.finished_at)

    def test_raises_on_empty_input(self):
        job = MappingJob.objects.create(project=self.project)
        with self.assertRaises(ValueError):
            build_cooccurrences(job, [])


class CoOccurrencesEndpointTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.project = make_project()
        self.client.force_authenticate(user=self.project.owner)
        self.a = _entity("A")
        self.b = _entity("B")
        self.c = _entity("C")
        self.job = MappingJob.objects.create(
            project=self.project,
            status=MappingJob.Status.SUCCESS,
            finished_at=timezone.now(),
        )
        CoOccurrence.objects.create(
            job=self.job, entity_a=self.a, entity_b=self.b, weight=5
        )
        CoOccurrence.objects.create(
            job=self.job, entity_a=self.a, entity_b=self.c, weight=2
        )
        CoOccurrence.objects.create(
            job=self.job, entity_a=self.b, entity_b=self.c, weight=1
        )

    def test_returns_edges_sorted_by_weight(self):
        resp = self.client.get(
            reverse("mapping-cooccurrences"), {"project_id": self.project.id}
        )
        self.assertEqual(resp.status_code, 200)
        weights = [e["weight"] for e in resp.data["edges"]]
        self.assertEqual(weights, [5, 2, 1])
        self.assertEqual(resp.data["job_id"], self.job.id)
        self.assertEqual(resp.data["total"], 3)

    def test_min_weight_filter(self):
        resp = self.client.get(
            reverse("mapping-cooccurrences"),
            {"project_id": self.project.id, "min_weight": 2},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["total"], 2)
        self.assertEqual([e["weight"] for e in resp.data["edges"]], [5, 2])

    def test_explicit_job_id(self):
        other = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        resp = self.client.get(
            reverse("mapping-cooccurrences"),
            {"project_id": self.project.id, "job_id": other.id},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["job_id"], other.id)
        self.assertEqual(resp.data["total"], 0)

    def test_unknown_job_returns_404(self):
        resp = self.client.get(
            reverse("mapping-cooccurrences"),
            {"project_id": self.project.id, "job_id": 9999},
        )
        self.assertEqual(resp.status_code, 404)

    def test_no_job_available_returns_404(self):
        CoOccurrence.objects.all().delete()
        MappingJob.objects.all().delete()
        resp = self.client.get(
            reverse("mapping-cooccurrences"), {"project_id": self.project.id}
        )
        self.assertEqual(resp.status_code, 404)

    def test_invalid_params_return_400(self):
        resp = self.client.get(
            reverse("mapping-cooccurrences"),
            {"project_id": self.project.id, "min_weight": "abc"},
        )
        self.assertEqual(resp.status_code, 400)

    def test_limit_caps_results(self):
        resp = self.client.get(
            reverse("mapping-cooccurrences"),
            {"project_id": self.project.id, "limit": 1},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(resp.data["edges"]), 1)
        self.assertEqual(resp.data["edges"][0]["weight"], 5)
        self.assertEqual(resp.data["total"], 3)
