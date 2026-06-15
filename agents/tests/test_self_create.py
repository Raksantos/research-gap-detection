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


class IngestionScopingTests(TestCase):
    def setUp(self):
        self.project = make_project()

    def test_ingestion_node_is_noop_without_query(self):
        from agents.graphs.nodes import ingestion_node

        self.assertEqual(ingestion_node({"project_id": self.project.id}), {})

    def test_ingestion_then_mapping_scopes_map_to_query_docs(self):
        from agents.graphs.nodes import ingestion_node, mapping_node

        ingest_ret = {
            "persisted": 3,
            "per_source_counts": {"arxiv": 3},
            "document_ids": [10, 11, 12],
        }
        with patch("agents.tools_research.run_ingestion", _facade(ingest_ret)):
            ingest = ingestion_node({"project_id": self.project.id, "query": "robots"})

        self.assertEqual(ingest["ingested_document_ids"], [10, 11, 12])
        self.assertEqual(ingest["stats"]["ingestion"]["persisted"], 3)
        self.assertNotIn("document_ids", ingest["stats"]["ingestion"])

        with patch("agents.tools_research.run_mapping", _facade({"status": "success"})):
            mapped = mapping_node({"project_id": self.project.id, **ingest})

        mapping = MappingJob.objects.get()
        self.assertEqual(mapping.document_filter, {"document_ids": [10, 11, 12]})
        self.assertEqual(mapped["mapping_job_id"], mapping.id)


class RelatedJobBridgeTests(TransactionTestCase):
    def _run(self, **patches):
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
        return run

    def test_run_publishes_created_job_ids(self):
        run = self._run()
        self.assertEqual(run.status, AgentRun.Status.SUCCESS)
        mapping = MappingJob.objects.get()
        gap = GapDetectionJob.objects.get()
        self.assertEqual(run.mapping_job_id, mapping.id)
        self.assertEqual(run.gap_detection_job_id, gap.id)
        self.assertEqual(run.related_job_id, gap.id)

    def test_default_checkpointer_yields_final_state(self):
        # Production path: no injected checkpointer, so _build falls back to
        # get_checkpointer(). Guards the _drive switch to stream()+get_state()
        # against returning empty/stale final state outside tests.
        project = make_project()
        run = AgentRun.objects.create(
            graph=AgentRun.Graph.GAP_DETECTION,
            owner=project.owner,
            project=project,
            config={},
        )
        p1, p2 = _patch_facades()
        with p1, p2:
            start_run(run)  # no checkpointer= -> real default

        run.refresh_from_db()
        self.assertEqual(run.status, AgentRun.Status.SUCCESS)
        self.assertIn("mapping", run.stats)
        self.assertIn("gap_detection", run.stats)
        gap = GapDetectionJob.objects.get()
        self.assertEqual(run.gap_detection_job_id, gap.id)
        self.assertEqual(run.related_job_id, gap.id)

    def test_gap_job_id_is_bound_before_the_stage_runs(self):
        # The node must publish the id onto the AgentRun *before* the (long)
        # stage executes, so the UI can poll its progress mid-run.
        project = make_project()
        run = AgentRun.objects.create(
            graph=AgentRun.Graph.GAP_DETECTION,
            owner=project.owner,
            project=project,
            config={},
        )
        seen: dict = {}

        def capture(job_id, **kwargs):
            fresh = AgentRun.objects.get(pk=run.id)
            seen["bound_id"] = fresh.gap_detection_job_id
            return {"status": "success"}

        with (
            patch("agents.tools_research.run_mapping", _facade({"status": "success"})),
            patch("agents.tools_research.run_gap_detection", capture),
        ):
            start_run(run, checkpointer=MemorySaver())

        gap = GapDetectionJob.objects.get()
        self.assertEqual(seen["bound_id"], gap.id)
