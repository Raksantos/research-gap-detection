from __future__ import annotations

import math

from django.test import TestCase

from ingestion.models import Document
from mapping.models import CoOccurrence, DocumentEntity, Entity, MappingJob
from mapping.services.graph import build_cooccurrences
from projects.testing import make_project

from gaps.services.rarity import RarityConfig, compute_rare_pairs


def _entity(name: str, type_: str = Entity.Type.METHOD) -> Entity:
    return Entity.objects.create(type=type_, name=name, normalized_name=name.lower())


def _doc(i: int) -> Document:
    return Document.objects.create(
        source="openalex", external_id=f"W{i}", title=f"Paper {i}"
    )


class ComputeRarePairsTests(TestCase):
    def setUp(self):
        self.project = make_project()
        self.bert = _entity("BERT", Entity.Type.METHOD)
        self.gpt = _entity("GPT", Entity.Type.METHOD)
        self.ner = _entity("NER", Entity.Type.TASK)
        self.qa = _entity("QA", Entity.Type.TASK)

        self.docs = [_doc(i) for i in range(8)]

        for i in range(4):
            DocumentEntity.objects.create(document=self.docs[i], entity=self.bert)
            DocumentEntity.objects.create(document=self.docs[i], entity=self.qa)
        DocumentEntity.objects.create(document=self.docs[4], entity=self.bert)
        DocumentEntity.objects.create(document=self.docs[4], entity=self.ner)
        for i in range(5, 8):
            DocumentEntity.objects.create(document=self.docs[i], entity=self.gpt)
            DocumentEntity.objects.create(document=self.docs[i], entity=self.ner)

        self.job = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        build_cooccurrences(self.job, self.docs)
        self.job.document_filter = {"document_ids": [d.id for d in self.docs]}
        self.job.save(update_fields=["document_filter"])

    def test_finds_rare_method_task_pair(self):
        pairs = compute_rare_pairs(self.job)
        self.assertEqual(len(pairs), 1)
        rare = pairs[0]
        ids = sorted([rare.entity_a_id, rare.entity_b_id])
        self.assertEqual(ids, sorted([self.bert.id, self.ner.id]))
        self.assertEqual(rare.pair_count, 1)
        self.assertEqual(rare.support_doc_ids, [self.docs[4].id])

    def test_rarity_score_is_in_unit_interval(self):
        pairs = compute_rare_pairs(self.job)
        for p in pairs:
            self.assertGreaterEqual(p.rarity_score, 0.0)
            self.assertLessEqual(p.rarity_score, 1.0)

    def test_min_individual_filters_low_support_entities(self):
        pairs = compute_rare_pairs(
            self.job, RarityConfig(min_individual=10, max_pair=2)
        )
        self.assertEqual(pairs, [])

    def test_max_pair_filters_frequent_pairs(self):
        pairs = compute_rare_pairs(
            self.job, RarityConfig(min_individual=3, max_pair=10)
        )
        self.assertGreater(len(pairs), 1)
        first = pairs[0]
        ids = sorted([first.entity_a_id, first.entity_b_id])
        self.assertEqual(ids, sorted([self.bert.id, self.ner.id]))

    def test_disallowed_type_pair_skipped(self):
        roberta = _entity("RoBERTa", Entity.Type.METHOD)
        for d in self.docs[:4]:
            DocumentEntity.objects.create(document=d, entity=roberta)
        CoOccurrence.objects.filter(job=self.job).delete()
        build_cooccurrences(self.job, self.docs)
        pairs = compute_rare_pairs(self.job)
        for p in pairs:
            self.assertNotEqual(
                (p.entity_a_type, p.entity_b_type),
                (Entity.Type.METHOD, Entity.Type.METHOD),
            )

    def test_empty_when_no_document_ids(self):
        empty_job = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        self.assertEqual(compute_rare_pairs(empty_job), [])

    def test_npmi_math_sanity(self):
        ca, cb, cab, n = 5, 4, 1, 8
        pa, pb, pab = ca / n, cb / n, cab / n
        pmi = math.log(pab / (pa * pb))
        npmi = pmi / (-math.log(pab))
        expected_score = (1 - npmi) / 2

        pairs = compute_rare_pairs(self.job)
        self.assertAlmostEqual(pairs[0].rarity_score, expected_score, places=6)
