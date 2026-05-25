from django.db import IntegrityError, transaction
from django.test import TestCase

from ingestion.models import Document
from mapping.models import (
    Cluster,
    CoOccurrence,
    DocumentCluster,
    DocumentEmbedding,
    DocumentEntity,
    Entity,
    MappingJob,
)
from projects.testing import make_project


class MappingModelsTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.doc = Document.objects.create(
            source="openalex", external_id="W1", title="Paper One"
        )
        cls.doc2 = Document.objects.create(
            source="arxiv", external_id="A1", title="Paper Two"
        )
        cls.job = MappingJob.objects.create(project=make_project())

    def test_mapping_job_defaults(self):
        self.assertEqual(self.job.status, MappingJob.Status.PENDING)
        self.assertEqual(self.job.stats, {})
        self.assertEqual(self.job.document_filter, {})

    def test_document_embedding_one_to_one(self):
        DocumentEmbedding.objects.create(
            document=self.doc,
            model_name="all-MiniLM-L6-v2",
            dim=3,
            vector=[0.1, 0.2, 0.3],
        )
        with self.assertRaises(IntegrityError), transaction.atomic():
            DocumentEmbedding.objects.create(
                document=self.doc,
                model_name="all-MiniLM-L6-v2",
                dim=3,
                vector=[0.4, 0.5, 0.6],
            )

    def test_cluster_document_membership(self):
        cluster = Cluster.objects.create(
            job=self.job, label="rag", keywords=["retrieval", "augmented"], size=1
        )
        DocumentCluster.objects.create(document=self.doc, cluster=cluster, score=0.9)
        self.assertEqual(cluster.documents.count(), 1)
        self.assertEqual(self.doc.clusters.first(), cluster)

    def test_entity_unique_by_type_and_normalized_name(self):
        Entity.objects.create(
            type=Entity.Type.METHOD, name="BERT", normalized_name="bert"
        )
        with self.assertRaises(IntegrityError), transaction.atomic():
            Entity.objects.create(
                type=Entity.Type.METHOD, name="bert", normalized_name="bert"
            )
        Entity.objects.create(
            type=Entity.Type.DATASET, name="BERT", normalized_name="bert"
        )

    def test_document_entity_unique(self):
        entity = Entity.objects.create(
            type=Entity.Type.DATASET, name="SQuAD", normalized_name="squad"
        )
        DocumentEntity.objects.create(document=self.doc, entity=entity, confidence=0.8)
        with self.assertRaises(IntegrityError), transaction.atomic():
            DocumentEntity.objects.create(document=self.doc, entity=entity)

    def test_cooccurrence_requires_ordered_pair(self):
        a = Entity.objects.create(
            type=Entity.Type.METHOD, name="A", normalized_name="a"
        )
        b = Entity.objects.create(
            type=Entity.Type.METHOD, name="B", normalized_name="b"
        )
        CoOccurrence.objects.create(job=self.job, entity_a=a, entity_b=b, weight=2)
        with self.assertRaises(IntegrityError), transaction.atomic():
            CoOccurrence.objects.create(job=self.job, entity_a=b, entity_b=a)
