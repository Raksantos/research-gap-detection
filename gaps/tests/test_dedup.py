from __future__ import annotations

from django.contrib.auth import get_user_model
from django.test import TestCase

from gaps.models import Gap, GapDetectionJob
from gaps.services.dedup import deduplicate_job_gaps, duplicate_gap_ids
from mapping.models import MappingJob
from projects.models import Project

User = get_user_model()


class FakeEmbedder:
    """Returns canned vectors keyed by the exact summary text."""

    model_name = "fake"

    def __init__(self, mapping):
        self._mapping = mapping

    def encode(self, texts):
        return [self._mapping[text] for text in texts]


def _job():
    owner = User.objects.create_user(username="o", password="x")
    project = Project.objects.create(owner=owner, name="P")
    mapping_job = MappingJob.objects.create(
        project=project, status=MappingJob.Status.SUCCESS
    )
    return GapDetectionJob.objects.create(
        project=project, mapping_job=mapping_job, status=GapDetectionJob.Status.SUCCESS
    )


class DedupTests(TestCase):
    def setUp(self):
        self.job = _job()

    def _gap(self, summary, rarity, support=1):
        return Gap.objects.create(
            job=self.job,
            type=Gap.Type.RARE_COMBINATION,
            summary=summary,
            rarity_score=rarity,
            support_count=support,
        )

    def test_merges_near_duplicates_keeping_best(self):
        a = self._gap("rl with gnn", rarity=0.5)
        b = self._gap("reinforcement learning and graph nets", rarity=0.9)
        c = self._gap("diffusion models", rarity=0.3)
        emb = FakeEmbedder(
            {
                "rl with gnn": [1.0, 0.0],
                "reinforcement learning and graph nets": [1.0, 0.0],
                "diffusion models": [0.0, 1.0],
            }
        )
        drop = duplicate_gap_ids([a, b, c], emb, threshold=0.92)
        self.assertEqual(drop, {a.id})

    def test_deduplicate_job_gaps_deletes_in_place(self):
        self._gap("x", rarity=0.5)
        self._gap("y", rarity=0.9)
        emb = FakeEmbedder({"x": [1.0, 0.0], "y": [1.0, 0.0]})
        removed = deduplicate_job_gaps(self.job, emb, threshold=0.9)
        self.assertEqual(removed, 1)
        self.assertEqual(Gap.objects.filter(job=self.job).count(), 1)

    def test_distinct_gaps_are_kept(self):
        a = self._gap("x", rarity=0.5)
        b = self._gap("y", rarity=0.9)
        emb = FakeEmbedder({"x": [1.0, 0.0], "y": [0.0, 1.0]})
        self.assertEqual(duplicate_gap_ids([a, b], emb, threshold=0.92), set())
