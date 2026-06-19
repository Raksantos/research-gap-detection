from __future__ import annotations

from unittest.mock import patch

from django.test import SimpleTestCase, override_settings

from gaps.models import Gap, GapDetectionJob
from gaps.tasks import _build_agent_drafter, run_gap_detection_job
from gaps.tests.test_pipeline import FakeGateway, _BaseRarePairFixture


@override_settings(CELERY_TASK_ALWAYS_EAGER=True, CELERY_TASK_EAGER_PROPAGATES=True)
class RunGapDetectionJobTaskTests(_BaseRarePairFixture):
    SUPPORT_DOC_ABSTRACT = "We leave BERT for NER for future work."

    def test_task_runs_pipeline_and_returns_stats(self):
        job = GapDetectionJob.objects.create(
            project=self.mapping_job.project, mapping_job=self.mapping_job
        )
        with patch("agents.llm.build_gateway", return_value=FakeGateway()):
            result = run_gap_detection_job.delay(job.id).get()

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["job_id"], job.id)
        self.assertEqual(result["stats"]["gaps_created"], 1)

        job.refresh_from_db()
        self.assertEqual(job.status, GapDetectionJob.Status.SUCCESS)
        self.assertEqual(Gap.objects.filter(job=job).count(), 1)

    def test_task_marks_failed_when_mapping_job_has_no_documents(self):
        from mapping.models import MappingJob

        empty_mapping = MappingJob.objects.create(
            project=self.project,
            status=MappingJob.Status.SUCCESS,
            document_filter={"document_ids": []},
        )
        job = GapDetectionJob.objects.create(
            project=self.project, mapping_job=empty_mapping
        )
        with (
            patch("agents.llm.build_gateway", return_value=FakeGateway()),
            self.assertRaises(ValueError),
        ):
            run_gap_detection_job.delay(job.id).get()

        job.refresh_from_db()
        self.assertEqual(job.status, GapDetectionJob.Status.FAILED)
        self.assertIn("no documents", job.error)


class _FakeAgentGateway:
    """LLMGateway stub returning distinct writer/reviewer JSON by prompt kind."""

    def __init__(self):
        self.model = "fake"
        self.base_url = ""
        self.prompt_version = "test"

    def chat_json(
        self,
        *,
        kind,
        system,
        user,
        schema=None,
        max_tokens=None,
        force_refresh=False,
    ):
        if kind == "agent-writer-gap":
            return {"reasoning_steps": ["w"], "summary": "S", "rationale": "R"}, False
        if kind == "agent-reviewer-gap":
            return (
                {
                    "reasoning_steps": ["rev"],
                    "action": "rewrite",
                    "critique": "tighten",
                    "suggested_edits": {"summary": "S2"},
                },
                False,
            )
        return {}, False


class AgentDrafterTests(SimpleTestCase):
    """Covers the Writer + Reviewer drafter used when use_agents is enabled."""

    def test_drafter_runs_writer_then_reviewer_and_applies_rewrite(self):
        """The drafter writes, reviews, applies an approved rewrite, and keeps reasoning."""
        drafter = _build_agent_drafter(_FakeAgentGateway())
        drafted = drafter("BERT", "NER", ["future work on BERT for NER"])
        self.assertEqual(drafted.summary, "S2")
        self.assertEqual(drafted.rationale, "R")
        self.assertEqual(drafted.review_action, "rewrite")
        self.assertIn("w", drafted.reasoning)
        self.assertIn("rev", drafted.reasoning)
