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
        # Three popular methods and three popular tasks; we engineer the
        # co-occurrence graph so that ONE pair is rare-but-plausible:
        #   bert × ner: each appears in 4+ docs, but together in only 1.
        # The other pairs co-occur frequently.
        self.project = make_project()
        self.bert = _entity("BERT", Entity.Type.METHOD)
        self.gpt = _entity("GPT", Entity.Type.METHOD)
        self.ner = _entity("NER", Entity.Type.TASK)
        self.qa = _entity("QA", Entity.Type.TASK)

        self.docs = [_doc(i) for i in range(8)]

        # 0..3: bert+qa  (bert,qa together x4)
        for i in range(4):
            DocumentEntity.objects.create(document=self.docs[i], entity=self.bert)
            DocumentEntity.objects.create(document=self.docs[i], entity=self.qa)
        # 4: bert+ner  (the rare pair, only one doc)
        DocumentEntity.objects.create(document=self.docs[4], entity=self.bert)
        DocumentEntity.objects.create(document=self.docs[4], entity=self.ner)
        # 5..7: gpt+ner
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
        # bert(5 docs) × ner(4 docs) co-occur in 1 doc → rare-but-plausible
        # bert(5) × qa(4) co-occur in 4 → too frequent, excluded
        # gpt(3) × ner(4) co-occur in 3 → too frequent, excluded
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
        # Raise threshold so the only-one-side-popular case disappears.
        pairs = compute_rare_pairs(
            self.job, RarityConfig(min_individual=10, max_pair=2)
        )
        self.assertEqual(pairs, [])

    def test_max_pair_filters_frequent_pairs(self):
        # Loosen pair cap; bert×qa(4) and gpt×ner(3) become eligible by count
        # but they have high NPMI, so rarity_score will be low. Sorting puts
        # bert×ner first.
        pairs = compute_rare_pairs(
            self.job, RarityConfig(min_individual=3, max_pair=10)
        )
        self.assertGreater(len(pairs), 1)
        first = pairs[0]
        ids = sorted([first.entity_a_id, first.entity_b_id])
        self.assertEqual(ids, sorted([self.bert.id, self.ner.id]))

    def test_disallowed_type_pair_skipped(self):
        # Add a method×method co-occurrence; should never appear.
        roberta = _entity("RoBERTa", Entity.Type.METHOD)
        for d in self.docs[:4]:
            DocumentEntity.objects.create(document=d, entity=roberta)
        # rebuild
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
        # Manual NPMI for bert×ner: ca=5, cb=4, cab=1, N=8.
        ca, cb, cab, n = 5, 4, 1, 8
        pa, pb, pab = ca / n, cb / n, cab / n
        pmi = math.log(pab / (pa * pb))
        npmi = pmi / (-math.log(pab))
        expected_score = (1 - npmi) / 2

        pairs = compute_rare_pairs(self.job)
        self.assertAlmostEqual(pairs[0].rarity_score, expected_score, places=6)
