from __future__ import annotations

import httpx
from django.test import TestCase

from feasibility.models import ExternalLookupCache
from feasibility.services.benchmark_check import assess_benchmark_availability
from feasibility.services.dataset_check import assess_dataset_availability
from feasibility.services.external_clients import GitHubClient, HuggingFaceClient
from feasibility.services.framework_check import assess_framework_availability
from gaps.models import Gap, GapDetectionJob
from mapping.models import Entity, MappingJob


def _entity(name: str, type_: str) -> Entity:
    return Entity.objects.create(
        type=type_, name=name, normalized_name=name.lower()
    )


class _BaseGapFixture(TestCase):
    def setUp(self):
        self.mapping = MappingJob.objects.create(status=MappingJob.Status.SUCCESS)
        self.job = GapDetectionJob.objects.create(
            mapping_job=self.mapping, status=GapDetectionJob.Status.SUCCESS
        )

    def gap(self, entity_a: Entity | None, entity_b: Entity | None) -> Gap:
        return Gap.objects.create(
            job=self.job,
            type=Gap.Type.RARE_COMBINATION,
            entity_a=entity_a,
            entity_b=entity_b,
            summary="Test gap",
        )


class ExternalClientTests(TestCase):
    def test_huggingface_cache_hit_skips_second_http_call(self):
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json=[{"id": "squad"}])

        client = HuggingFaceClient(transport=httpx.MockTransport(handler))
        first = client.search_datasets("squad")
        second = client.search_datasets("squad")

        self.assertEqual(first, second)
        self.assertEqual(first[0]["name"], "squad")
        self.assertEqual(calls, 1)
        self.assertEqual(ExternalLookupCache.objects.count(), 1)

    def test_github_maps_repository_hits(self):
        payload = {
            "items": [
                {
                    "full_name": "huggingface/transformers",
                    "html_url": "https://github.com/huggingface/transformers",
                    "stargazers_count": 150000,
                }
            ]
        }

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=payload)

        client = GitHubClient(transport=httpx.MockTransport(handler))
        repos = client.search_repos("transformers")
        self.assertEqual(repos[0]["name"], "huggingface/transformers")
        self.assertEqual(repos[0]["stars"], 150000)


class HeuristicTests(_BaseGapFixture):
    def test_dataset_entity_scores_one(self):
        squad = _entity("SQuAD", Entity.Type.DATASET)
        gap = self.gap(squad, None)
        score, matches, failed = assess_dataset_availability(
            gap, HuggingFaceClient()
        )
        self.assertEqual(score, 1.0)
        self.assertFalse(failed)
        self.assertEqual(matches[0]["name"], "SQuAD")

    def test_dataset_falls_back_to_hf(self):
        bert = _entity("BERT", Entity.Type.METHOD)
        gap = self.gap(bert, None)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=[{"id": "bert-dataset"}])

        score, matches, failed = assess_dataset_availability(
            gap, HuggingFaceClient(transport=httpx.MockTransport(handler))
        )
        self.assertEqual(score, 0.7)
        self.assertFalse(failed)
        self.assertEqual(matches[0]["name"], "bert-dataset")

    def test_framework_dictionary_scores_one(self):
        bert = _entity("BERT", Entity.Type.METHOD)
        gap = self.gap(bert, None)
        score, matches, failed = assess_framework_availability(
            gap, GitHubClient()
        )
        self.assertEqual(score, 1.0)
        self.assertFalse(failed)
        self.assertEqual(matches[0]["name"], "Transformers")

    def test_benchmark_direct_and_partial_scores(self):
        squad = _entity("SQuAD", Entity.Type.DATASET)
        f1 = _entity("F1", Entity.Type.METRIC)
        direct_score, direct_matches = assess_benchmark_availability(
            self.gap(squad, f1)
        )
        self.assertEqual(direct_score, 1.0)
        self.assertEqual(direct_matches[0]["name"], "SQuAD/F1")

        partial_score, partial_matches = assess_benchmark_availability(
            self.gap(squad, None)
        )
        self.assertEqual(partial_score, 0.5)
        self.assertTrue(partial_matches)
