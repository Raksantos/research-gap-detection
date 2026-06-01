from __future__ import annotations

from typing import Any
from unittest.mock import patch

from django.test import TransactionTestCase
from langgraph.checkpoint.memory import MemorySaver

from agents.models import AgentRun
from agents.runner import resume_run, start_run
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


class HITLRunnerTests(TransactionTestCase):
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
        self.gap = Gap.objects.create(
            job=self.job,
            type=Gap.Type.RARE_COMBINATION,
            rarity_score=0.9,
            summary="A candidate gap",
        )
        self.run = AgentRun.objects.create(
            graph=AgentRun.Graph.END_TO_END,
            owner=self.project.owner,
            project=self.project,
            config={
                "mapping_job_id": self.mapping.id,
                "gap_detection_job_id": self.job.id,
                "hitl": {"gap_approval": True},
            },
        )

    def test_pauses_at_gap_approval_then_resumes_to_success(self):
        checkpointer = MemorySaver()  # shared across start + resume
        p1, p2, p3, p4 = _patch_facades()

        with p1, p2, p3, p4:
            start_run(self.run, checkpointer=checkpointer)

        self.run.refresh_from_db()
        self.assertEqual(self.run.status, AgentRun.Status.AWAITING_HUMAN_REVIEW)
        self.assertEqual(self.run.current_node, "gap_approval")
        review = self.run.reviews.get()
        self.assertEqual(review.node, "gap_approval")
        self.assertEqual(review.payload_in["gaps"][0]["id"], self.gap.id)
        self.assertIsNone(review.decided_at)

        with p1, p2, p3, p4:
            resume_run(
                self.run,
                {"approved_gap_ids": [self.gap.id]},
                decided_by_id=self.project.owner.id,
                checkpointer=checkpointer,
            )

        self.run.refresh_from_db()
        self.assertEqual(self.run.status, AgentRun.Status.SUCCESS)
        self.assertIn("feasibility", self.run.stats)
        self.assertIn("prioritize", self.run.stats)
        review.refresh_from_db()
        self.assertIsNotNone(review.decided_at)
        self.assertEqual(review.payload_out["approved_gap_ids"], [self.gap.id])
        self.assertEqual(review.decided_by_id, self.project.owner.id)

    def test_hitl_off_runs_straight_through_and_explains(self):
        self.run.config = {
            "mapping_job_id": self.mapping.id,
            "gap_detection_job_id": self.job.id,
            "hitl": {"gap_approval": False},
        }
        self.run.save(update_fields=["config"])
        p1, p2, p3, p4 = _patch_facades()

        with p1, p2, p3, p4:
            start_run(self.run, checkpointer=MemorySaver())

        self.run.refresh_from_db()
        self.assertEqual(self.run.status, AgentRun.Status.SUCCESS)
        self.assertEqual(self.run.reviews.count(), 0)
        # The terminal explanation stage ran on the real gap rows.
        self.assertIn("explanation", self.run.stats)
        self.assertIn("confidence_summary", self.run.stats["explanation"])

    def test_run_metrics_reports_runtime_and_stage_count(self):
        from agents.runner import run_metrics

        p1, p2, p3, p4 = _patch_facades()
        with p1, p2, p3, p4:
            self.run.config = {**self.run.config, "hitl": {"gap_approval": False}}
            self.run.save(update_fields=["config"])
            start_run(self.run, checkpointer=MemorySaver())

        self.run.refresh_from_db()
        metrics = run_metrics(self.run)
        self.assertIsNotNone(metrics["runtime_seconds"])
        self.assertGreaterEqual(metrics["runtime_seconds"], 0.0)
        self.assertEqual(metrics["stages_completed"], len(self.run.stats))
        self.assertIn("explanation", metrics["stages"])
