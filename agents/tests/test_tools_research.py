from __future__ import annotations

from unittest.mock import patch

from django.test import SimpleTestCase

from agents.tools_research import (
    build_research_tools,
    run_feasibility,
    run_gap_detection,
    run_mapping,
)


class ResearchToolsDelegationTests(SimpleTestCase):
    def test_run_mapping_delegates_to_task_layer(self):
        with patch(
            "mapping.tasks.execute_mapping_job",
            return_value={"job_id": 7, "status": "success", "stats": {}},
        ) as mock:
            out = run_mapping(7)
        mock.assert_called_once_with(7)
        self.assertEqual(out["status"], "success")

    def test_run_gap_detection_passes_max_gaps(self):
        with patch(
            "gaps.tasks.execute_gap_detection_job",
            return_value={"job_id": 3, "status": "success", "stats": {}},
        ) as mock:
            out = run_gap_detection(3, max_gaps=5)
        mock.assert_called_once_with(3, max_gaps=5)
        self.assertEqual(out["job_id"], 3)

    def test_run_feasibility_summarizes_assessment_count(self):
        with (
            patch(
                "feasibility.services.pipeline.run_feasibility_assessment",
                return_value=[object(), object()],
            ) as mock,
            patch("feasibility.services.pipeline.build_ollama", return_value=object()),
        ):
            out = run_feasibility(9, max_gaps=2)
        self.assertEqual(out, {"gap_detection_job_id": 9, "assessed_count": 2})
        _, kwargs = mock.call_args
        self.assertEqual(kwargs["max_gaps"], 2)


class BuildResearchToolsTests(SimpleTestCase):
    def test_registry_exposes_the_pipeline_tools(self):
        registry = build_research_tools()
        self.assertEqual(
            sorted(registry.names()),
            [
                "run_explanation",
                "run_feasibility",
                "run_gap_detection",
                "run_ingestion",
                "run_mapping",
                "run_prioritization",
            ],
        )
        # Schemas must be derivable for create_react_agent.
        for tool in registry.as_list():
            self.assertTrue(tool.description)
