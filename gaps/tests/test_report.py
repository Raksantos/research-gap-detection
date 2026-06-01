from __future__ import annotations

from django.test import TestCase
from django.urls import reverse
from rest_framework.test import APIClient

from feasibility.models import FeasibilityAssessment
from gaps.models import Gap, GapDetectionJob, GapEvidence
from gaps.services.report import (
    ABSTAIN,
    HIGH,
    MEDIUM,
    build_report,
    classify_confidence,
)
from ingestion.models import Document
from mapping.models import Entity, MappingJob
from projects.testing import make_project


class ClassifyConfidenceTests(TestCase):
    class _Ev:
        def __init__(self, c):
            self.llm_confidence = c

    def test_abstains_without_support_or_evidence(self):
        level, reason = classify_confidence(0, [])
        self.assertEqual(level, ABSTAIN)
        self.assertIn("no corpus support", reason)

    def test_high_with_strong_support_and_evidence(self):
        level, _ = classify_confidence(3, [self._Ev(0.9), self._Ev(0.8)])
        self.assertEqual(level, HIGH)

    def test_medium_with_some_support_but_weak_evidence(self):
        level, _ = classify_confidence(1, [self._Ev(0.0)])
        self.assertEqual(level, MEDIUM)


class BuildReportTests(TestCase):
    def setUp(self):
        self.project = make_project()
        self.mapping = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        self.job = GapDetectionJob.objects.create(
            project=self.project,
            mapping_job=self.mapping,
            status=GapDetectionJob.Status.SUCCESS,
            stats={"documents": 5},
        )
        self.bert = Entity.objects.create(
            type=Entity.Type.METHOD, name="BERT", normalized_name="bert"
        )
        self.ner = Entity.objects.create(
            type=Entity.Type.TASK, name="NER", normalized_name="ner"
        )
        self.doc = Document.objects.create(
            source="arxiv", external_id="X1", title="Paper", doi="10.0/x1"
        )
        # Ranked gap with feasibility and strong evidence -> HIGH.
        self.top = Gap.objects.create(
            job=self.job,
            type=Gap.Type.FUTURE_WORK,
            entity_a=self.bert,
            entity_b=self.ner,
            rarity_score=0.9,
            support_count=3,
            summary="Apply BERT to NER.",
            rationale="rarely combined",
            priority_rank=1,
        )
        GapEvidence.objects.create(
            gap=self.top,
            document=self.doc,
            phrase_type=GapEvidence.PhraseType.FUTURE_WORK,
            quote="leave BERT for NER to future work",
            llm_confidence=0.9,
        )
        FeasibilityAssessment.objects.create(
            gap=self.top,
            overall_score=0.7,
            dataset_score=0.8,
            cost_tier=FeasibilityAssessment.Tier.LOW,
            complexity_tier=FeasibilityAssessment.Tier.MED,
            maturity_tier=FeasibilityAssessment.Tier.HIGH,
            matched_datasets=["CoNLL"],
            justification="public datasets exist",
            llm_model="test",
        )
        # Unranked gap with no support/evidence -> ABSTAIN, sorts last.
        self.weak = Gap.objects.create(
            job=self.job,
            type=Gap.Type.RARE_COMBINATION,
            entity_a=self.bert,
            entity_b=self.ner,
            rarity_score=0.1,
            support_count=0,
            summary="weak",
        )

    def test_orders_ranked_first_and_classifies_confidence(self):
        report = build_report(self.job)
        ops = report["opportunities"]
        self.assertEqual([o["gap_id"] for o in ops], [self.top.id, self.weak.id])
        self.assertEqual(ops[0]["confidence"]["level"], HIGH)
        self.assertEqual(ops[1]["confidence"]["level"], ABSTAIN)

    def test_joins_feasibility_and_evidence(self):
        op = build_report(self.job)["opportunities"][0]
        self.assertEqual(op["feasibility"]["overall_score"], 0.7)
        self.assertEqual(op["feasibility"]["matched_datasets"], ["CoNLL"])
        self.assertEqual(
            op["extracted_facts"][0]["quote"], "leave BERT for NER to future work"
        )
        # Inferred opportunity is kept distinct from extracted facts.
        self.assertEqual(op["inferred"]["summary"], "Apply BERT to NER.")

    def test_metrics_and_confidence_summary(self):
        report = build_report(self.job)
        self.assertEqual(report["metrics"]["total_gaps"], 2)
        self.assertEqual(report["metrics"]["assessed_gaps"], 1)
        self.assertEqual(report["metrics"]["ranked_gaps"], 1)
        self.assertEqual(report["metrics"]["abstained"], 1)
        self.assertEqual(report["metrics"]["pipeline_stats"], {"documents": 5})
        self.assertEqual(report["confidence_summary"][HIGH], 1)
        self.assertEqual(report["confidence_summary"][ABSTAIN], 1)

    def test_top_n_truncates(self):
        report = build_report(self.job, top_n=1)
        self.assertEqual(len(report["opportunities"]), 1)

    def test_report_digest_is_compact(self):
        from gaps.services.report import report_digest

        digest = report_digest(self.job)
        self.assertEqual(set(digest), {"confidence_summary", "metrics", "top"})
        self.assertEqual(digest["confidence_summary"][HIGH], 1)
        self.assertEqual(digest["top"][0]["gap_id"], self.top.id)
        # The digest must not carry the full opportunity payload.
        self.assertNotIn("opportunities", digest)

    def test_run_explanation_facade_returns_digest(self):
        from agents.tools_research import run_explanation

        result = run_explanation(self.job.id)
        self.assertIn("confidence_summary", result)
        self.assertIn("metrics", result)


class GapReportEndpointTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.project = make_project()
        self.client.force_authenticate(user=self.project.owner)
        self.mapping = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        self.job = GapDetectionJob.objects.create(
            project=self.project,
            mapping_job=self.mapping,
            status=GapDetectionJob.Status.SUCCESS,
        )
        Gap.objects.create(
            job=self.job,
            type=Gap.Type.FUTURE_WORK,
            rarity_score=0.5,
            support_count=1,
            summary="g",
            priority_rank=1,
        )

    def test_report_returns_opportunities(self):
        resp = self.client.get(reverse("gaps-job-report", args=[self.job.id]))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["job_id"], self.job.id)
        self.assertEqual(len(resp.data["opportunities"]), 1)
        self.assertIn("confidence_summary", resp.data)
        self.assertIn("metrics", resp.data)

    def test_report_unknown_job_returns_404(self):
        resp = self.client.get(reverse("gaps-job-report", args=[9999]))
        self.assertEqual(resp.status_code, 404)

    def test_report_invalid_top_n_returns_400(self):
        resp = self.client.get(
            reverse("gaps-job-report", args=[self.job.id]), {"top_n": "abc"}
        )
        self.assertEqual(resp.status_code, 400)
