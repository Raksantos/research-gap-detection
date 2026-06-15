from __future__ import annotations

from typing import Any
from unittest.mock import patch

from django.test import TransactionTestCase, override_settings
from django.urls import reverse
from rest_framework.test import APIClient

from agents.models import AgentRun
from gaps.models import Gap, GapDetectionJob
from mapping.models import MappingJob
from projects.testing import make_project


def _facade(ret: dict) -> Any:
    def fn(*args: Any, **kwargs: Any) -> dict:
        return ret

    return fn


def _patch_facades():
    return (
        patch("agents.tools_research.run_mapping", _facade({"status": "success"})),
        patch(
            "agents.tools_research.run_gap_detection", _facade({"status": "success"})
        ),
        patch("agents.tools_research.run_feasibility", _facade({"assessed_count": 1})),
        patch("agents.tools_research.run_prioritization", _facade({"ranked": 1})),
    )


@override_settings(CELERY_TASK_ALWAYS_EAGER=True, CELERY_TASK_EAGER_PROPAGATES=True)
class AgentRunEndpointTests(TransactionTestCase):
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
        self.gap = Gap.objects.create(
            job=self.job,
            type=Gap.Type.RARE_COMBINATION,
            rarity_score=0.9,
            summary="A candidate gap",
        )

    def _create_run(self) -> str:
        p1, p2, p3, p4 = _patch_facades()
        with p1, p2, p3, p4:
            resp = self.client.post(
                reverse("agent-runs"),
                {
                    "graph": "end_to_end",
                    "project_id": self.project.id,
                    "config": {
                        "mapping_job_id": self.mapping.id,
                        "gap_detection_job_id": self.job.id,
                        "hitl": {"gap_approval": True},
                    },
                },
                format="json",
            )
        self.assertEqual(resp.status_code, 202, resp.content)
        return resp.data["run_id"]

    def test_create_pauses_at_gap_approval_then_resume_completes(self):
        run_id = self._create_run()

        # Eager task already ran and paused at the HITL node.
        detail = self.client.get(reverse("agent-run-detail", args=[run_id]))
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.data["status"], "awaiting_human_review")
        self.assertEqual(detail.data["current_node"], "gap_approval")
        self.assertEqual(detail.data["pending_review"]["gaps"][0]["id"], self.gap.id)

        p1, p2, p3, p4 = _patch_facades()
        with p1, p2, p3, p4:
            resume = self.client.post(
                reverse("agent-run-resume", args=[run_id]),
                {
                    "node": "gap_approval",
                    "decision": {"approved_gap_ids": [self.gap.id]},
                },
                format="json",
            )
        self.assertEqual(resume.status_code, 202, resume.content)

        detail = self.client.get(reverse("agent-run-detail", args=[run_id]))
        self.assertEqual(detail.data["status"], "success")
        self.assertIn("prioritize", detail.data["stats"])
        self.assertIsNone(detail.data["pending_review"])

    def test_resume_rejected_when_not_awaiting_review(self):
        run = AgentRun.objects.create(
            graph=AgentRun.Graph.END_TO_END,
            owner=self.project.owner,
            project=self.project,
            status=AgentRun.Status.PENDING,
        )
        resp = self.client.post(
            reverse("agent-run-resume", args=[str(run.id)]),
            {"node": "gap_approval", "decision": {}},
            format="json",
        )
        self.assertEqual(resp.status_code, 400)

    def test_other_users_run_is_404(self):
        other = make_project()
        foreign = AgentRun.objects.create(
            graph=AgentRun.Graph.END_TO_END,
            owner=other.owner,
            project=other,
        )
        resp = self.client.get(reverse("agent-run-detail", args=[str(foreign.id)]))
        self.assertEqual(resp.status_code, 404)

    def test_create_unknown_project_is_404(self):
        resp = self.client.post(
            reverse("agent-runs"),
            {"graph": "end_to_end", "project_id": 999999},
            format="json",
        )
        self.assertEqual(resp.status_code, 404)
