from __future__ import annotations

import httpx
from django.test import TestCase, TransactionTestCase
from langchain_core.messages import AIMessage

from agents.researcher import ResearcherAgent
from agents.tests.test_base import FakeToolCallingModel
from feasibility.services.external_clients import GitHubClient, HuggingFaceClient
from gaps.models import Gap, GapDetectionJob
from mapping.models import Entity, MappingJob
from projects.testing import make_project


def _hf_with_dataset() -> HuggingFaceClient:
    return HuggingFaceClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=[{"id": "bio-ds"}])
        )
    )


def _gh_with_repo() -> GitHubClient:
    return GitHubClient(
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


class ResearcherAgentTests(TestCase):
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

    def test_researches_external_datasets_and_frameworks(self):
        method = Entity.objects.create(
            type=Entity.Type.METHOD,
            name="ObscureMethod",
            normalized_name="obscuremethod",
        )
        gap = Gap.objects.create(
            job=self.job,
            type=Gap.Type.RARE_COMBINATION,
            entity_a=method,
            summary="ObscureMethod for biomedical extraction",
        )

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


class ResearcherInvestigateTests(TransactionTestCase):
    """`investigate_gap` runs a LangGraph ReAct agent, whose nodes execute in
    worker threads. That needs TransactionTestCase (committed rows visible
    across threads) — a plain TestCase's single transaction deadlocks SQLite.
    """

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

    def _gap(self) -> Gap:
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

    def test_investigate_aggregates_tool_outputs_when_agent_calls_tools(self):
        gap = self._gap()
        # One tool call per turn (sequential) — mirrors how an agent typically
        # works and avoids parallel tool execution against the SQLite test DB.
        model = FakeToolCallingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "check_dataset_availability", "args": {}, "id": "c1"}
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "check_framework_availability", "args": {}, "id": "c2"}
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "check_benchmark_availability", "args": {}, "id": "c3"}
                    ],
                ),
                AIMessage(content="Found datasets and frameworks."),
            ]
        )
        agent = ResearcherAgent(
            hf=_hf_with_dataset(), gh=_gh_with_repo(), chat_model=model
        )
        result = agent.investigate_gap(gap)

        # Scores reflect the external lookups the agent's tool calls triggered.
        self.assertEqual(result.dataset_score, 0.7)
        self.assertEqual(result.matched_datasets[0]["name"], "bio-ds")
        self.assertEqual(result.framework_score, 0.6)
        self.assertEqual(result.matched_frameworks[0]["name"], "owner/toolkit")

    def test_investigate_falls_back_for_uncalled_checks(self):
        gap = self._gap()
        # Agent calls no tools at all — fallback must still produce all scores.
        model = FakeToolCallingModel(responses=[AIMessage(content="No tools needed.")])
        agent = ResearcherAgent(
            hf=_hf_with_dataset(), gh=_gh_with_repo(), chat_model=model
        )
        result = agent.investigate_gap(gap)

        self.assertEqual(result.dataset_score, 0.7)
        self.assertEqual(result.framework_score, 0.6)
        self.assertIsInstance(result.benchmark_score, float)
