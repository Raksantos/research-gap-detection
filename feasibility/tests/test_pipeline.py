from __future__ import annotations

from typing import Any

from django.test import TestCase

from feasibility.models import FeasibilityAssessment
from feasibility.services.external_clients import GitHubClient, HuggingFaceClient
from feasibility.services.pipeline import run_feasibility_assessment
from gaps.models import Gap, GapDetectionJob
from mapping.models import Entity, MappingJob
from projects.testing import make_project


class FakeGateway:
    """LLMGateway stub returning canned feasibility JSON by prompt kind."""

    def __init__(self):
        self.model = "fake-feasibility"
        self.base_url = ""
        self.prompt_version = "feasibility-test"
        self.calls: list[str] = []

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
        self.calls.append(kind)
        if kind == "feasibility-cost":
            return {"tier": "low", "rationale": "cheap"}, False
        if kind == "feasibility-complexity":
            return {"tier": "med", "rationale": "some integration"}, False
        if kind == "feasibility-maturity":
            return {"tier": "low", "rationale": "well established"}, False
        return {"justification": "Feasible because data and tooling exist."}, False


class PipelineTests(TestCase):
    def setUp(self):
        self.project = make_project()
        self.mapping = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        self.job = GapDetectionJob.objects.create(
            project=self.project,
            mapping_job=self.mapping,
            status=GapDetectionJob.Status.SUCCESS,
        )
        self.bert = Entity.objects.create(
            type=Entity.Type.METHOD, name="BERT", normalized_name="bert"
        )
        self.squad = Entity.objects.create(
            type=Entity.Type.DATASET, name="SQuAD", normalized_name="squad"
        )
        self.gap = Gap.objects.create(
            job=self.job,
            type=Gap.Type.RARE_COMBINATION,
            entity_a=self.bert,
            entity_b=self.squad,
            rarity_score=0.9,
            summary="BERT on SQuAD needs evaluation",
        )

    def test_pipeline_creates_and_overwrites_assessment(self):
        assessments = run_feasibility_assessment(
            self.job.id,
            gateway=FakeGateway(),
            hf=HuggingFaceClient(),
            gh=GitHubClient(),
        )
        self.assertEqual(len(assessments), 1)
        assessment = assessments[0]
        self.assertEqual(assessment.gap_id, self.gap.id)
        self.assertEqual(assessment.dataset_score, 1.0)
        self.assertEqual(assessment.framework_score, 1.0)
        self.assertEqual(assessment.cost_tier, "low")
        self.assertEqual(assessment.complexity_tier, "med")
        self.assertIn("Feasible", assessment.justification)
        self.assertEqual(FeasibilityAssessment.objects.count(), 1)

        run_feasibility_assessment(
            self.job.id,
            weights={
                "dataset": 1,
                "benchmark": 0,
                "framework": 0,
                "cost": 0,
                "complexity": 0,
                "maturity": 0,
            },
            gateway=FakeGateway(),
            hf=HuggingFaceClient(),
            gh=GitHubClient(),
        )
        self.assertEqual(FeasibilityAssessment.objects.count(), 1)
        assessment.refresh_from_db()
        self.assertEqual(assessment.overall_score, 1.0)
