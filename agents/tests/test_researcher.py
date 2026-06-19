from __future__ import annotations

import httpx
from django.test import TestCase

from agents.researcher import ResearcherAgent
from feasibility.services.external_clients import GitHubClient, HuggingFaceClient
from gaps.models import Gap, GapDetectionJob
from mapping.models import Entity, MappingJob
from projects.testing import make_project


class ResearcherAgentTests(TestCase):
    """Covers the deterministic Chain-of-Thought researcher."""

    def setUp(self):
        """Create a project, mapping job, and gap-detection job fixture."""
        self.project = make_project()
        self.mapping = MappingJob.objects.create(
            project=self.project, status=MappingJob.Status.SUCCESS
        )
        self.job = GapDetectionJob.objects.create(
            project=self.project,
            mapping_job=self.mapping,
            status=GapDetectionJob.Status.SUCCESS,
        )

    def _gap(self) -> Gap:
        """Return a gap whose single entity has no curated resources."""
        method = Entity.objects.create(
            type=Entity.Type.METHOD,
            name="ObscureMethod",
            normalized_name="obscuremethod",
        )
        return Gap.objects.create(
            job=self.job,
            type=Gap.Type.RARE_COMBINATION,
            entity_a=method,
            summary="ObscureMethod for biomedical extraction",
        )

    def test_researches_external_datasets_and_frameworks(self):
        """All three checks run and external matches drive the scores."""
        gap = self._gap()
        hf = HuggingFaceClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json=[{"id": "bio-ds"}])
            )
        )
        gh = GitHubClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "full_name": "owner/toolkit",
                                "html_url": "https://github.com/owner/toolkit",
                                "stargazers_count": 250,
                            }
                        ]
                    },
                )
            )
        )

        result = ResearcherAgent(hf=hf, gh=gh).research_gap(gap)

        self.assertEqual(result.dataset_score, 0.7)
        self.assertEqual(result.matched_datasets[0]["name"], "bio-ds")
        self.assertEqual(result.framework_score, 0.6)
        self.assertEqual(result.matched_frameworks[0]["name"], "owner/toolkit")
        self.assertFalse(result.external_lookup_failed["huggingface"])
        self.assertFalse(result.external_lookup_failed["github"])

    def test_reasoning_steps_trace_each_check(self):
        """The CoT trace records a line for every availability check."""
        gap = self._gap()
        hf = HuggingFaceClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=[]))
        )
        gh = GitHubClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={"items": []})
            )
        )

        result = ResearcherAgent(hf=hf, gh=gh).research_gap(gap)

        joined = " ".join(result.reasoning_steps)
        self.assertIn("dataset", joined)
        self.assertIn("benchmark", joined)
        self.assertIn("framework", joined)
