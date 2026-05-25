from __future__ import annotations

from django.test import TestCase
from django.urls import reverse
from rest_framework.test import APIClient

from ingestion.models import Document
from mapping.models import (
    Cluster,
    CoOccurrence,
    DocumentCluster,
    DocumentEntity,
    Entity,
    MappingJob,
)
from projects.testing import make_project


def _doc(i: int) -> Document:
    return Document.objects.create(
        source="arxiv", external_id=f"A{i}", title=f"Paper {i}"
    )


def _entity(type_: str, name: str) -> Entity:
    return Entity.objects.create(type=type_, name=name, normalized_name=name.lower())


class MappingJobSummaryTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.project = make_project()
        self.client.force_authenticate(user=self.project.owner)
        self.job = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        self.other_job = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )

        self.in_docs = [_doc(i) for i in range(3)]
        self.out_doc = _doc(99)

        self.job.document_filter = {"document_ids": [d.id for d in self.in_docs]}
        self.job.stats = {"documents": 3, "clusters": 2}
        self.job.save(update_fields=["document_filter", "stats"])

        c1 = Cluster.objects.create(
            job=self.job, label="big", keywords=["bert"], size=2
        )
        c2 = Cluster.objects.create(
            job=self.job, label="small", keywords=["rag"], size=1
        )
        DocumentCluster.objects.create(document=self.in_docs[0], cluster=c1)
        DocumentCluster.objects.create(document=self.in_docs[1], cluster=c1)
        DocumentCluster.objects.create(document=self.in_docs[2], cluster=c2)

        self.bert = _entity(Entity.Type.METHOD, "BERT")
        self.rag = _entity(Entity.Type.METHOD, "RAG")
        self.squad = _entity(Entity.Type.DATASET, "SQuAD")
        self.qa = _entity(Entity.Type.TASK, "QA")
        self.f1 = _entity(Entity.Type.METRIC, "F1")

        # BERT in all 3 in-docs + the out-of-scope doc — but only in-scope should count
        for d in [*self.in_docs, self.out_doc]:
            DocumentEntity.objects.create(document=d, entity=self.bert)
        DocumentEntity.objects.create(document=self.in_docs[0], entity=self.rag)
        DocumentEntity.objects.create(document=self.in_docs[1], entity=self.rag)
        DocumentEntity.objects.create(document=self.in_docs[0], entity=self.squad)
        DocumentEntity.objects.create(document=self.in_docs[0], entity=self.qa)
        DocumentEntity.objects.create(document=self.in_docs[0], entity=self.f1)

        CoOccurrence.objects.create(
            job=self.job,
            entity_a=min(self.bert, self.rag, key=lambda e: e.id),
            entity_b=max(self.bert, self.rag, key=lambda e: e.id),
            weight=5,
        )
        CoOccurrence.objects.create(
            job=self.job,
            entity_a=min(self.bert, self.squad, key=lambda e: e.id),
            entity_b=max(self.bert, self.squad, key=lambda e: e.id),
            weight=1,
        )

    def test_returns_summary_payload(self):
        resp = self.client.get(reverse("mapping-job-summary", args=[self.job.id]))
        self.assertEqual(resp.status_code, 200)
        data = resp.data

        self.assertEqual(data["job_id"], self.job.id)
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["stats"]["documents"], 3)

        self.assertEqual([t["label"] for t in data["topics"]], ["big", "small"])

        # BERT should be top method with count=3 (NOT 4 — out-of-scope doc excluded)
        methods = {m["name"]: m["document_count"] for m in data["top_methods"]}
        self.assertEqual(methods["BERT"], 3)
        self.assertEqual(methods["RAG"], 2)

        datasets = [d["name"] for d in data["top_datasets"]]
        self.assertEqual(datasets, ["SQuAD"])

        self.assertEqual([t["name"] for t in data["top_tasks"]], ["QA"])
        self.assertEqual([m["name"] for m in data["top_metrics"]], ["F1"])

        cooc = data["top_cooccurrences"]
        self.assertEqual(len(cooc), 2)
        self.assertEqual(cooc[0]["weight"], 5)
        self.assertEqual(cooc[1]["weight"], 1)

    def test_unknown_job_returns_404(self):
        resp = self.client.get(reverse("mapping-job-summary", args=[9999]))
        self.assertEqual(resp.status_code, 404)

    def test_respects_limits(self):
        resp = self.client.get(
            reverse("mapping-job-summary", args=[self.job.id]),
            {"topics_limit": 1, "entities_limit": 1, "cooc_limit": 1},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(resp.data["topics"]), 1)
        self.assertEqual(len(resp.data["top_methods"]), 1)
        self.assertEqual(resp.data["top_methods"][0]["name"], "BERT")
        self.assertEqual(len(resp.data["top_cooccurrences"]), 1)

    def test_invalid_limit_returns_400(self):
        resp = self.client.get(
            reverse("mapping-job-summary", args=[self.job.id]),
            {"topics_limit": "abc"},
        )
        self.assertEqual(resp.status_code, 400)

    def test_job_without_document_filter_returns_empty_entity_rankings(self):
        empty = MappingJob.objects.create(
            project=self.project,
            status=MappingJob.Status.SUCCESS,
            document_filter={},
        )
        resp = self.client.get(reverse("mapping-job-summary", args=[empty.id]))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["top_methods"], [])
        self.assertEqual(resp.data["top_cooccurrences"], [])
