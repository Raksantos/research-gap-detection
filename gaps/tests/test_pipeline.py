from __future__ import annotations

from collections.abc import Callable

from django.test import TestCase

from gaps.models import Gap, GapDetectionJob, GapEvidence
from gaps.services.llm_client import (
    ClassificationResult,
    GapSummary,
    OllamaClient,
)
from gaps.services.pipeline import run_gap_detection_pipeline
from ingestion.models import Document
from mapping.models import DocumentEntity, Entity, MappingJob
from mapping.services.graph import build_cooccurrences
from projects.testing import make_project


PT = GapEvidence.PhraseType


def _empty_classification() -> ClassificationResult:
    return ClassificationResult(
        has_implicit_gap=False,
        gap_phrases=[],
        candidate_gap_topics=[],
        raw={"has_implicit_gap": False, "gap_phrases": [], "candidate_gap_topics": []},
        cached=False,
    )


class FakeOllamaClient(OllamaClient):
    """OllamaClient subclass that returns canned data without HTTP."""

    def __init__(
        self,
        *,
        classify_fn: Callable[[str, str], ClassificationResult] | None = None,
        summary: GapSummary | None = None,
        model: str = "fake-model",
        base_url: str = "http://fake",
    ):
        # NOTE: deliberately skip super().__init__ — we don't need the
        # cache/transport machinery here.
        self.model = model
        self.base_url = base_url
        self.timeout_seconds = 0.0
        self.prompt_version = "test"
        self._classify_fn = classify_fn or (
            lambda title, abstract: _empty_classification()
        )
        self._summary = summary or GapSummary(
            summary="auto-summary",
            rationale="auto-rationale",
            raw={"summary": "auto-summary", "rationale": "auto-rationale"},
            cached=False,
        )
        self.classify_calls = 0
        self.summary_calls = 0
        self.summary_inputs: list[tuple[str, str, list[str]]] = []

    def classify_abstract(self, title: str, abstract: str) -> ClassificationResult:
        self.classify_calls += 1
        return self._classify_fn(title, abstract)

    def summarize_gap(
        self,
        entity_a_name: str,
        entity_b_name: str,
        evidence_quotes: list[str],
    ) -> GapSummary:
        self.summary_calls += 1
        self.summary_inputs.append(
            (entity_a_name, entity_b_name, list(evidence_quotes))
        )
        return self._summary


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

        # 0..3: bert+qa
        for i in range(4):
            DocumentEntity.objects.create(document=self.docs[i], entity=self.bert)
            DocumentEntity.objects.create(document=self.docs[i], entity=self.qa)
        # 4: bert+ner — the rare pair, only one supporting doc
        DocumentEntity.objects.create(document=self.docs[4], entity=self.bert)
        DocumentEntity.objects.create(document=self.docs[4], entity=self.ner)
        # 5..7: gpt+ner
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
        # Subclasses override; default keeps abstracts uniform.
        return self.SUPPORT_DOC_ABSTRACT

    def _new_job(self) -> GapDetectionJob:
        return GapDetectionJob.objects.create(
            project=self.mapping_job.project, mapping_job=self.mapping_job
        )


class HappyPathTests(_BaseRarePairFixture):
    SUPPORT_DOC_ABSTRACT = "We leave the application of BERT to NER for future work."

    def test_creates_one_gap_from_one_rare_pair(self):
        ollama = FakeOllamaClient()
        job = self._new_job()
        run_gap_detection_pipeline(job, self.mapping_job, ollama)

        job.refresh_from_db()
        self.assertEqual(job.status, GapDetectionJob.Status.SUCCESS)
        self.assertIsNotNone(job.finished_at)

        gaps = list(Gap.objects.filter(job=job))
        self.assertEqual(len(gaps), 1)
        gap = gaps[0]
        ids = sorted([gap.entity_a_id, gap.entity_b_id])
        self.assertEqual(ids, sorted([self.bert.id, self.ner.id]))

        # Regex on the support doc fired → gap typed as future_work.
        self.assertEqual(gap.type, Gap.Type.FUTURE_WORK)
        self.assertEqual(gap.summary, "auto-summary")
        self.assertEqual(gap.rationale, "auto-rationale")

        evidence = list(GapEvidence.objects.filter(gap=gap))
        self.assertGreaterEqual(len(evidence), 1)
        # support_count is the number of distinct evidence docs.
        self.assertEqual(gap.support_count, len({e.document_id for e in evidence}))

    def test_stats_are_populated(self):
        ollama = FakeOllamaClient()
        job = self._new_job()
        run_gap_detection_pipeline(job, self.mapping_job, ollama)
        job.refresh_from_db()
        stats = job.stats
        self.assertEqual(stats["documents"], 8)
        self.assertEqual(stats["rare_pairs"], 1)
        self.assertEqual(stats["gaps_created"], 1)
        self.assertGreaterEqual(stats["regex_hits"], 1)
        # 8 docs but only docs with non-empty abstract are classified.
        self.assertEqual(stats["llm_calls"] + stats["llm_cache_hits"], 8)

    def test_snapshots_llm_model_and_base_url(self):
        ollama = FakeOllamaClient(model="m1", base_url="http://test:11434")
        job = self._new_job()
        run_gap_detection_pipeline(job, self.mapping_job, ollama)
        job.refresh_from_db()
        self.assertEqual(job.llm_model, "m1")
        self.assertEqual(job.llm_base_url, "http://test:11434")


class TypePriorityTests(_BaseRarePairFixture):
    """Locks tie-breaking: future_work > limitation > under/remains > LLM-only > rare."""

    def test_future_work_regex_wins_over_llm_implicit(self):
        # Support doc has a future_work regex match. LLM also says "implicit".
        # Future_work must win.
        self.docs[4].abstract = "We leave BERT for NER for future work."
        self.docs[4].save(update_fields=["abstract"])

        def classify(title: str, abstract: str) -> ClassificationResult:
            return ClassificationResult(
                has_implicit_gap=True,
                gap_phrases=[],
                candidate_gap_topics=[],
                raw={},
                cached=False,
            )

        ollama = FakeOllamaClient(classify_fn=classify)
        job = self._new_job()
        run_gap_detection_pipeline(job, self.mapping_job, ollama)

        gap = Gap.objects.get(job=job)
        self.assertEqual(gap.type, Gap.Type.FUTURE_WORK)

    def test_llm_implicit_only_yields_underexplored_topic(self):
        # No regex anywhere; LLM marks support doc as implicit.
        self.docs[4].abstract = "Plain abstract with no signal."
        self.docs[4].save(update_fields=["abstract"])

        def classify(title: str, abstract: str) -> ClassificationResult:
            implicit = "no signal" in abstract
            return ClassificationResult(
                has_implicit_gap=implicit,
                gap_phrases=[],
                candidate_gap_topics=[],
                raw={"has_implicit_gap": implicit},
                cached=False,
            )

        ollama = FakeOllamaClient(classify_fn=classify)
        job = self._new_job()
        run_gap_detection_pipeline(job, self.mapping_job, ollama)

        gap = Gap.objects.get(job=job)
        self.assertEqual(gap.type, Gap.Type.UNDEREXPLORED_TOPIC)

    def test_no_evidence_falls_through_to_rare_combination(self):
        self.docs[4].abstract = "Plain abstract with no signal."
        self.docs[4].save(update_fields=["abstract"])

        ollama = FakeOllamaClient()  # default: empty classification
        job = self._new_job()
        run_gap_detection_pipeline(job, self.mapping_job, ollama)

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
            run_gap_detection_pipeline(job, empty_mapping, FakeOllamaClient())
        job.refresh_from_db()
        self.assertEqual(job.status, GapDetectionJob.Status.FAILED)
        self.assertIn("no documents", job.error)
        self.assertIsNotNone(job.finished_at)

    def test_llm_failure_propagates_and_marks_failed(self):
        def classify_boom(title: str, abstract: str) -> ClassificationResult:
            raise RuntimeError("ollama exploded")

        ollama = FakeOllamaClient(classify_fn=classify_boom)
        job = self._new_job()
        with self.assertRaises(RuntimeError):
            run_gap_detection_pipeline(job, self.mapping_job, ollama)
        job.refresh_from_db()
        self.assertEqual(job.status, GapDetectionJob.Status.FAILED)
        self.assertIn("ollama exploded", job.error)
        self.assertIsNotNone(job.finished_at)
        self.assertEqual(Gap.objects.filter(job=job).count(), 0)


class MaxGapsTests(_BaseRarePairFixture):
    def test_max_gaps_limits_creation(self):
        ollama = FakeOllamaClient()
        job = self._new_job()
        run_gap_detection_pipeline(job, self.mapping_job, ollama, max_gaps=0)
        self.assertEqual(Gap.objects.filter(job=job).count(), 0)
        job.refresh_from_db()
        self.assertEqual(job.stats["gaps_created"], 0)
        # With max_gaps=0 we should NOT call summarize at all.
        self.assertEqual(ollama.summary_calls, 0)
