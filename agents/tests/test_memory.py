from __future__ import annotations

from typing import Sequence

from django.test import SimpleTestCase, TestCase

from agents import memory as memory_mod
from agents.memory import make_recaller
from agents.models import AgentMemory
from agents.reviewer import ReviewerAgent
from agents.tests._helpers import make_gateway


class _FakeEmbedder:
    model_name = "fake"

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.0] * 384 for _ in texts]


class MemoryUpsertTests(TestCase):
    def test_upsert_stores_a_scoped_memory(self):
        record = memory_mod.upsert(
            "writer", "a prior gap summary", embedder=_FakeEmbedder()
        )
        self.assertEqual(AgentMemory.objects.count(), 1)
        self.assertEqual(record.scope, "writer")
        self.assertEqual(record.content, "a prior gap summary")


class RecallerWiringTests(TestCase):
    def test_reviewer_injects_recalled_notes_into_prompt(self):
        gateway, recorder = make_gateway(
            [{"action": "approve", "critique": "ok", "suggested_edits": {}}]
        )
        agent = ReviewerAgent(
            gateway, memory_recall=lambda query: ["note A", "note B"]
        )
        agent.review_gap_draft(
            summary="s",
            rationale="r",
            entity_a="A",
            entity_b="B",
            evidence_quotes=["q"],
        )
        sent_user = recorder.calls[0]["messages"][1]["content"]
        self.assertIn("Prior review notes", sent_user)
        self.assertIn("note A", sent_user)


class MakeRecallerTests(SimpleTestCase):
    def test_make_recaller_returns_query_callable(self):
        recaller = make_recaller("writer", project_id=1)
        self.assertTrue(callable(recaller))
