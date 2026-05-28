from __future__ import annotations

import httpx
from django.test import TestCase

from agents.researcher import ResearcherAgent
from feasibility.services.external_clients import GitHubClient, HuggingFaceClient
from gaps.models import Gap, GapDetectionJob
from mapping.models import Entity, MappingJob
from projects.testing import make_project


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
