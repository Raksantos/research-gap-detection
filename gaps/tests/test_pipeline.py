from __future__ import annotations

from collections.abc import Callable
from typing import Any

from django.test import TestCase

from gaps.models import Gap, GapDetectionJob, GapEvidence
from gaps.services.pipeline import run_gap_detection_pipeline
from ingestion.models import Document
from mapping.models import DocumentEntity, Entity, MappingJob
from mapping.services.graph import build_cooccurrences
from projects.testing import make_project


PT = GapEvidence.PhraseType


class FakeGateway:
    """LLMGateway stand-in returning canned JSON by prompt kind, no network."""

    def __init__(
        self,
        *,
        classify_fn: Callable[[str], dict[str, Any]] | None = None,
        summary: dict[str, Any] | None = None,
        model: str = "fake-model",
        base_url: str = "",
    ):
        self.model = model
        self.base_url = base_url
        self.prompt_version = "test"
        self._classify_fn = classify_fn
        self._summary = summary or {
            "summary": "auto-summary",
            "rationale": "auto-rationale",
        }
        self.classify_calls = 0
        self.summary_calls = 0
        self.summary_inputs: list[str] = []

    def chat_json(
        self,
        *,
        kind: str,
        system: str,
        user: str,
        schema: Any = None,
        max_tokens: int | None = None,
        force_refresh: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        if kind == "classify":
            self.classify_calls += 1
            if self._classify_fn is not None:
                return self._classify_fn(user), False
            return {
                "has_implicit_gap": False,
                "gap_phrases": [],
                "candidate_gap_topics": [],
            }, False
        if kind == "summarize":
            self.summary_calls += 1
            self.summary_inputs.append(user)
            return dict(self._summary), False
        return {}, False


def _doc(i: int, abstract: str = "") -> Document:
    return Document.objects.create(
        source="arxiv",
        external_id=f"A{i}",
        title=f"Paper {i}",
        abstract=abstract,
    )


def _entity(name: str, type_: str = Entity.Type.METHOD) -> Entity:
    return Entity.objects.create(type=type_, name=name, normalized_name=name.lower())


class _BaseRarePairFixture(TestCase):
    """Sets up the same rare-pair graph used by test_rarity, parameterised
    with per-doc abstracts so each pipeline test can pick its evidence shape.
    """

    SUPPORT_DOC_ABSTRACT = "Default abstract."

    def setUp(self):
        self.project = make_project()
        self.bert = _entity("BERT", Entity.Type.METHOD)
        self.gpt = _entity("GPT", Entity.Type.METHOD)
        self.ner = _entity("NER", Entity.Type.TASK)
        self.qa = _entity("QA", Entity.Type.TASK)

        self.docs: list[Document] = []
        for i in range(8):
            self.docs.append(_doc(i, abstract=self._abstract_for(i)))

        for i in range(4):
            DocumentEntity.objects.create(document=self.docs[i], entity=self.bert)
            DocumentEntity.objects.create(document=self.docs[i], entity=self.qa)
        DocumentEntity.objects.create(document=self.docs[4], entity=self.bert)
        DocumentEntity.objects.create(document=self.docs[4], entity=self.ner)
        for i in range(5, 8):
            DocumentEntity.objects.create(document=self.docs[i], entity=self.gpt)
            DocumentEntity.objects.create(document=self.docs[i], entity=self.ner)

        self.mapping_job = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        build_cooccurrences(self.mapping_job, self.docs)
        self.mapping_job.document_filter = {"document_ids": [d.id for d in self.docs]}
        self.mapping_job.save(update_fields=["document_filter"])

    def _abstract_for(self, i: int) -> str:
        return self.SUPPORT_DOC_ABSTRACT

    def _new_job(self) -> GapDetectionJob:
        return GapDetectionJob.objects.create(
            project=self.mapping_job.project, mapping_job=self.mapping_job
        )


class HappyPathTests(_BaseRarePairFixture):
    SUPPORT_DOC_ABSTRACT = "We leave the application of BERT to NER for future work."

    def test_creates_one_gap_from_one_rare_pair(self):
        gateway = FakeGateway()
        job = self._new_job()
        run_gap_detection_pipeline(job, self.mapping_job, gateway)

        job.refresh_from_db()
        self.assertEqual(job.status, GapDetectionJob.Status.SUCCESS)
        self.assertIsNotNone(job.finished_at)

        gaps = list(Gap.objects.filter(job=job))
        self.assertEqual(len(gaps), 1)
        gap = gaps[0]
        ids = sorted([gap.entity_a_id, gap.entity_b_id])
        self.assertEqual(ids, sorted([self.bert.id, self.ner.id]))

        self.assertEqual(gap.type, Gap.Type.FUTURE_WORK)
        self.assertEqual(gap.summary, "auto-summary")
        self.assertEqual(gap.rationale, "auto-rationale")

        evidence = list(GapEvidence.objects.filter(gap=gap))
        self.assertGreaterEqual(len(evidence), 1)
        self.assertEqual(gap.support_count, len({e.document_id for e in evidence}))

    def test_stats_are_populated(self):
        gateway = FakeGateway()
        job = self._new_job()
        run_gap_detection_pipeline(job, self.mapping_job, gateway)
        job.refresh_from_db()
        stats = job.stats
        self.assertEqual(stats["documents"], 8)
        self.assertEqual(stats["rare_pairs"], 1)
        self.assertEqual(stats["gaps_created"], 1)
        self.assertGreaterEqual(stats["regex_hits"], 1)
        self.assertEqual(stats["llm_calls"] + stats["llm_cache_hits"], 8)

    def test_snapshots_llm_model_and_base_url(self):
        gateway = FakeGateway(model="m1", base_url="http://test:11434")
        job = self._new_job()
        run_gap_detection_pipeline(job, self.mapping_job, gateway)
        job.refresh_from_db()
        self.assertEqual(job.llm_model, "m1")
        self.assertEqual(job.llm_base_url, "http://test:11434")


class TypePriorityTests(_BaseRarePairFixture):
    """Locks tie-breaking: future_work > limitation > under/remains > LLM-only > rare."""

    def test_future_work_regex_wins_over_llm_implicit(self):
        self.docs[4].abstract = "We leave BERT for NER for future work."
        self.docs[4].save(update_fields=["abstract"])

        def classify(user: str) -> dict[str, Any]:
            return {
                "has_implicit_gap": True,
                "gap_phrases": [],
                "candidate_gap_topics": [],
            }

        gateway = FakeGateway(classify_fn=classify)
        job = self._new_job()
        run_gap_detection_pipeline(job, self.mapping_job, gateway)

        gap = Gap.objects.get(job=job)
        self.assertEqual(gap.type, Gap.Type.FUTURE_WORK)

    def test_llm_implicit_only_yields_underexplored_topic(self):
        self.docs[4].abstract = "Plain abstract with no signal."
        self.docs[4].save(update_fields=["abstract"])

        def classify(user: str) -> dict[str, Any]:
            implicit = "no signal" in user
            return {
                "has_implicit_gap": implicit,
                "gap_phrases": [],
                "candidate_gap_topics": [],
            }

        gateway = FakeGateway(classify_fn=classify)
        job = self._new_job()
        run_gap_detection_pipeline(job, self.mapping_job, gateway)

        gap = Gap.objects.get(job=job)
        self.assertEqual(gap.type, Gap.Type.UNDEREXPLORED_TOPIC)

    def test_no_evidence_falls_through_to_rare_combination(self):
        self.docs[4].abstract = "Plain abstract with no signal."
        self.docs[4].save(update_fields=["abstract"])

        gateway = FakeGateway()
        job = self._new_job()
        run_gap_detection_pipeline(job, self.mapping_job, gateway)

        gap = Gap.objects.get(job=job)
        self.assertEqual(gap.type, Gap.Type.RARE_COMBINATION)


class FailureTests(_BaseRarePairFixture):
    def test_marks_job_failed_when_mapping_job_has_no_documents(self):
        empty_mapping = MappingJob.objects.create(
            project=self.project,
            status=MappingJob.Status.SUCCESS,
            document_filter={"document_ids": []},
        )
        job = GapDetectionJob.objects.create(
            project=self.project, mapping_job=empty_mapping
        )
        with self.assertRaises(ValueError):
            run_gap_detection_pipeline(job, empty_mapping, FakeGateway())
        job.refresh_from_db()
        self.assertEqual(job.status, GapDetectionJob.Status.FAILED)
        self.assertIn("no documents", job.error)
        self.assertIsNotNone(job.finished_at)

    def test_llm_failure_propagates_and_marks_failed(self):
        def classify_boom(user: str) -> dict[str, Any]:
            raise RuntimeError("llm exploded")

        gateway = FakeGateway(classify_fn=classify_boom)
        job = self._new_job()
        with self.assertRaises(RuntimeError):
            run_gap_detection_pipeline(job, self.mapping_job, gateway)
        job.refresh_from_db()
        self.assertEqual(job.status, GapDetectionJob.Status.FAILED)
        self.assertIn("llm exploded", job.error)
        self.assertIsNotNone(job.finished_at)
        self.assertEqual(Gap.objects.filter(job=job).count(), 0)


class MaxGapsTests(_BaseRarePairFixture):
    def test_max_gaps_limits_creation(self):
        gateway = FakeGateway()
        job = self._new_job()
        run_gap_detection_pipeline(job, self.mapping_job, gateway, max_gaps=0)
        self.assertEqual(Gap.objects.filter(job=job).count(), 0)
        job.refresh_from_db()
        self.assertEqual(job.stats["gaps_created"], 0)
        self.assertEqual(gateway.summary_calls, 0)
