from __future__ import annotations

from typing import Any
from unittest.mock import patch

from django.test import TestCase, TransactionTestCase
from langgraph.checkpoint.memory import MemorySaver

from agents.graphs.gap_detection import build_gap_detection_graph
from agents.models import AgentRun
from agents.runner import start_run
from gaps.models import GapDetectionJob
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
    )


class AutoCreateJobTests(TestCase):
    def setUp(self):
        self.project = make_project()

    def test_creates_mapping_and_gap_jobs_when_ids_absent(self):
        p1, p2 = _patch_facades()
        with p1, p2:
            graph = build_gap_detection_graph()
            final = graph.invoke({"project_id": self.project.id, "stats": {}})

        mapping = MappingJob.objects.get()
        self.assertEqual(mapping.project_id, self.project.id)
        # Empty filter => the whole project corpus.
        self.assertEqual(mapping.document_filter, {})

        gap = GapDetectionJob.objects.get()
        self.assertEqual(gap.project_id, self.project.id)
        self.assertEqual(gap.mapping_job_id, mapping.id)

        # The created ids are written back into the state for downstream stages.
        self.assertEqual(final["mapping_job_id"], mapping.id)
        self.assertEqual(final["gap_detection_job_id"], gap.id)

    def test_reuses_existing_jobs_and_creates_nothing(self):
        mapping = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        gap = GapDetectionJob.objects.create(
            project=self.project,
            mapping_job=mapping,
            status=GapDetectionJob.Status.SUCCESS,
        )

        p1, p2 = _patch_facades()
        with p1, p2:
            graph = build_gap_detection_graph()
            final = graph.invoke(
                {
                    "project_id": self.project.id,
                    "mapping_job_id": mapping.id,
                    "gap_detection_job_id": gap.id,
                    "stats": {},
                }
            )

        self.assertEqual(MappingJob.objects.count(), 1)
        self.assertEqual(GapDetectionJob.objects.count(), 1)
        self.assertEqual(final["mapping_job_id"], mapping.id)
        self.assertEqual(final["gap_detection_job_id"], gap.id)


class RelatedJobBridgeTests(TransactionTestCase):
    def test_related_job_id_set_to_created_gap_job(self):
        project = make_project()
        run = AgentRun.objects.create(
            graph=AgentRun.Graph.GAP_DETECTION,
            owner=project.owner,
            project=project,
            config={},  # no ids => self-create end to end
        )

        p1, p2 = _patch_facades()
        with p1, p2:
            start_run(run, checkpointer=MemorySaver())

        run.refresh_from_db()
        self.assertEqual(run.status, AgentRun.Status.SUCCESS)
        gap = GapDetectionJob.objects.get()
        self.assertEqual(run.related_job_id, gap.id)
