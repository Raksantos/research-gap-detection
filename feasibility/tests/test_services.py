from __future__ import annotations

import httpx
from django.test import TestCase

from feasibility.models import ExternalLookupCache
from feasibility.services.benchmark_check import assess_benchmark_availability
from feasibility.services.dataset_check import assess_dataset_availability
from feasibility.services.external_clients import (
    ExternalLookupError,
    GitHubClient,
    HuggingFaceClient,
)
from feasibility.services.framework_check import assess_framework_availability
from gaps.models import Gap, GapDetectionJob
from mapping.models import Entity, MappingJob
from projects.testing import make_project


def _entity(name: str, type_: str) -> Entity:
    return Entity.objects.create(type=type_, name=name, normalized_name=name.lower())


class _BaseGapFixture(TestCase):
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

    def test_huggingface_retry_exhausts_then_raises(self):
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(500, json={"error": "boom"})

        client = HuggingFaceClient(transport=httpx.MockTransport(handler))
        with self.assertRaises(ExternalLookupError):
            client.search_datasets("squad")
        self.assertEqual(calls, 3)
        # Failed lookups must NOT be cached.
        self.assertEqual(ExternalLookupCache.objects.count(), 0)

    def test_github_retry_exhausts_then_raises(self):
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(503, json={"error": "boom"})

        client = GitHubClient(transport=httpx.MockTransport(handler))
        with self.assertRaises(ExternalLookupError):
            client.search_repos("anything")
        self.assertEqual(calls, 3)
        self.assertEqual(ExternalLookupCache.objects.count(), 0)

    def test_force_refresh_bypasses_cache(self):
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json=[{"id": "squad"}])

        client = HuggingFaceClient(transport=httpx.MockTransport(handler))
        client.search_datasets("squad")
        client.search_datasets("squad", force_refresh=True)
        self.assertEqual(calls, 2)


class HeuristicTests(_BaseGapFixture):
    def test_dataset_entity_scores_one(self):
        squad = _entity("SQuAD", Entity.Type.DATASET)
        gap = self.gap(squad, None)
        score, matches, failed = assess_dataset_availability(gap, HuggingFaceClient())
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
        score, matches, failed = assess_framework_availability(gap, GitHubClient())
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

    def test_benchmark_no_match_scores_zero(self):
        unknown_dataset = _entity("UnknownDataset", Entity.Type.DATASET)
        score, matches = assess_benchmark_availability(self.gap(unknown_dataset, None))
        self.assertEqual(score, 0.0)
        self.assertEqual(matches, [])

    def test_dataset_returns_low_when_hf_returns_no_hits(self):
        method = _entity("ObscureMethod", Entity.Type.METHOD)
        gap = self.gap(method, None)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=[])

        score, matches, failed = assess_dataset_availability(
            gap, HuggingFaceClient(transport=httpx.MockTransport(handler))
        )
        self.assertEqual(score, 0.2)
        self.assertEqual(matches, [])
        self.assertFalse(failed)

    def test_dataset_degrades_gracefully_when_hf_fails(self):
        method = _entity("ObscureMethod", Entity.Type.METHOD)
        gap = self.gap(method, None)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={"error": "boom"})

        score, matches, failed = assess_dataset_availability(
            gap, HuggingFaceClient(transport=httpx.MockTransport(handler))
        )
        self.assertEqual(score, 0.2)
        self.assertEqual(matches, [])
        self.assertTrue(failed)

    def test_framework_falls_back_to_github(self):
        method = _entity("ObscureMethod", Entity.Type.METHOD)
        gap = self.gap(method, None)
        payload = {
            "items": [
                {
                    "full_name": "owner/repo",
                    "html_url": "https://github.com/owner/repo",
                    "stargazers_count": 250,
                }
            ]
        }

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=payload)

        score, matches, failed = assess_framework_availability(
            gap, GitHubClient(transport=httpx.MockTransport(handler))
        )
        self.assertAlmostEqual(score, 0.6)
        self.assertEqual(matches[0]["name"], "owner/repo")
        self.assertFalse(failed)

    def test_framework_returns_low_when_github_returns_no_hits(self):
        method = _entity("ObscureMethod", Entity.Type.METHOD)
        gap = self.gap(method, None)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"items": []})

        score, matches, failed = assess_framework_availability(
            gap, GitHubClient(transport=httpx.MockTransport(handler))
        )
        self.assertAlmostEqual(score, 0.1)
        self.assertEqual(matches, [])
        self.assertFalse(failed)

    def test_framework_degrades_gracefully_when_github_fails(self):
        method = _entity("ObscureMethod", Entity.Type.METHOD)
        gap = self.gap(method, None)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={"error": "boom"})

        score, matches, failed = assess_framework_availability(
            gap, GitHubClient(transport=httpx.MockTransport(handler))
        )
        self.assertAlmostEqual(score, 0.1)
        self.assertEqual(matches, [])
        self.assertTrue(failed)
