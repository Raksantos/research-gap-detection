from __future__ import annotations

from typing import Any
from unittest.mock import patch

from django.test import TestCase
from django.urls import reverse
from rest_framework.test import APIClient

from feasibility.models import FeasibilityAssessment
from gaps.models import Gap, GapDetectionJob
from mapping.models import Entity, MappingJob
from projects.testing import make_project


class FakeGateway:
    """LLMGateway stub returning canned feasibility JSON by prompt kind."""

    def __init__(self):
        self.model = "fake-model"
        self.base_url = ""
        self.prompt_version = "feasibility-test"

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
        if kind == "feasibility-cost":
            return {"tier": "low", "rationale": "cheap"}, False
        if kind == "feasibility-complexity":
            return {"tier": "low", "rationale": "easy"}, False
        if kind == "feasibility-maturity":
            return {"tier": "low", "rationale": "mature"}, False
        return {"justification": "Straightforward assessment."}, False


class FeasibilityEndpointTests(TestCase):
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
        self.bert = Entity.objects.create(
            type=Entity.Type.METHOD, name="BERT", normalized_name="bert"
        )
        self.gap = Gap.objects.create(
            job=self.job,
            type=Gap.Type.RARE_COMBINATION,
            entity_a=self.bert,
            rarity_score=0.8,
            summary="BERT feasibility",
        )

    def test_assess_endpoint_runs_pipeline(self):
        with patch("feasibility.views.build_gateway", return_value=FakeGateway()):
            resp = self.client.post(
                reverse("feasibility-assess"),
                {"gap_detection_job_id": self.job.id},
                format="json",
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["assessed_count"], 1)
        self.assertEqual(resp.data["assessments"][0]["gap_id"], self.gap.id)

    def test_list_and_detail(self):
        FeasibilityAssessment.objects.create(
            gap=self.gap,
            dataset_score=0.2,
            benchmark_score=0.0,
            framework_score=1.0,
            cost_score=1.0,
            complexity_score=0.5,
            maturity_score=1.0,
            overall_score=0.54,
            cost_tier="low",
            complexity_tier="med",
            maturity_tier="low",
            matched_datasets=[],
            matched_benchmarks=[],
            matched_frameworks=[{"name": "Transformers"}],
            justification="Text",
            config={"weights": {}},
            llm_model="fake",
            llm_raw={},
        )

        list_resp = self.client.get(
            reverse("feasibility-list"),
            {"gap_detection_job_id": self.job.id, "cost_tier": "low"},
        )
        self.assertEqual(list_resp.status_code, 200)
        self.assertEqual(len(list_resp.data), 1)

        detail_resp = self.client.get(reverse("feasibility-detail", args=[self.gap.id]))
        self.assertEqual(detail_resp.status_code, 200)
        self.assertEqual(detail_resp.data["overall_score"], 0.54)

    def test_missing_job_returns_404(self):
        resp = self.client.post(
            reverse("feasibility-assess"),
            {"gap_detection_job_id": 9999},
            format="json",
        )
        self.assertEqual(resp.status_code, 404)

    def test_rejects_non_success_gap_detection_job(self):
        pending = GapDetectionJob.objects.create(
            project=self.project,
            mapping_job=self.mapping,
            status=GapDetectionJob.Status.PENDING,
        )
        resp = self.client.post(
            reverse("feasibility-assess"),
            {"gap_detection_job_id": pending.id},
            format="json",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("must be 'success'", resp.data["detail"])

    def test_rejects_unknown_weight_key(self):
        with patch("feasibility.views.build_gateway", return_value=FakeGateway()):
            resp = self.client.post(
                reverse("feasibility-assess"),
                {
                    "gap_detection_job_id": self.job.id,
                    "weights": {"bogus": 0.5},
                },
                format="json",
            )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("bogus", resp.data["detail"])

    def test_rejects_all_zero_weights(self):
        with patch("feasibility.views.build_gateway", return_value=FakeGateway()):
            resp = self.client.post(
                reverse("feasibility-assess"),
                {
                    "gap_detection_job_id": self.job.id,
                    "weights": {
                        "dataset": 0,
                        "benchmark": 0,
                        "framework": 0,
                        "cost": 0,
                        "complexity": 0,
                        "maturity": 0,
                    },
                },
                format="json",
            )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("greater than zero", resp.data["detail"])

    def test_force_refresh_is_accepted(self):
        with patch("feasibility.views.build_gateway", return_value=FakeGateway()):
            resp = self.client.post(
                reverse("feasibility-assess"),
                {
                    "gap_detection_job_id": self.job.id,
                    "force_refresh": True,
                },
                format="json",
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["assessed_count"], 1)

    def test_max_gaps_limits_assessed_count(self):
        Gap.objects.create(
            job=self.job,
            type=Gap.Type.RARE_COMBINATION,
            entity_a=self.bert,
            rarity_score=0.3,
            summary="Second gap",
        )
        with patch("feasibility.views.build_gateway", return_value=FakeGateway()):
            resp = self.client.post(
                reverse("feasibility-assess"),
                {"gap_detection_job_id": self.job.id, "max_gaps": 1},
                format="json",
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["assessed_count"], 1)
        self.assertEqual(resp.data["assessments"][0]["gap_id"], self.gap.id)
