from __future__ import annotations

from django.test import TestCase
from django.urls import reverse
from rest_framework.test import APIClient

from ingestion.models import Document, ProjectDocument
from mapping.models import DocumentEntity, Entity
from mapping.services.extract import EntityMatcher, extract_entities
from projects.testing import make_project


SIMPLE_DICTS = {
    Entity.Type.METHOD: {
        "BERT": ["bert"],
        "RAG": ["rag", "retrieval-augmented generation"],
    },
    Entity.Type.DATASET: {
        "SQuAD": ["squad"],
    },
    Entity.Type.METRIC: {
        "F1": ["f1", "f1-score"],
        "Accuracy": ["accuracy"],
    },
}


class EntityMatcherTests(TestCase):
    def setUp(self):
        self.matcher = EntityMatcher(SIMPLE_DICTS)

    def test_matches_aliases_to_canonical_form(self):
        matches = self.matcher.match(
            "We apply Retrieval-Augmented Generation and fine-tune BERT."
        )
        self.assertEqual(matches[Entity.Type.METHOD], {"RAG", "BERT"})

    def test_is_case_insensitive(self):
        self.assertEqual(
            self.matcher.match("we use bert on squad"),
            {
                Entity.Type.METHOD: {"BERT"},
                Entity.Type.DATASET: {"SQuAD"},
            },
        )

    def test_respects_word_boundaries(self):
        # "RAG" should not match inside "dragon"
        self.assertNotIn(Entity.Type.METHOD, self.matcher.match("the dragon flies"))
        # "F1" should not match inside "F10"
        self.assertNotIn(Entity.Type.METRIC, self.matcher.match("version F10 is out"))

    def test_empty_text_returns_empty(self):
        self.assertEqual(self.matcher.match(""), {})

    def test_deduplicates_multiple_mentions(self):
        matches = self.matcher.match("BERT is great. We fine-tune BERT again.")
        self.assertEqual(matches[Entity.Type.METHOD], {"BERT"})


class ExtractServiceTests(TestCase):
    def setUp(self):
        self.doc = Document.objects.create(
            source="openalex",
            external_id="W1",
            title="RAG meets BERT",
            abstract="We evaluate on SQuAD using F1 and accuracy.",
        )
        self.matcher = EntityMatcher(SIMPLE_DICTS)

    def test_creates_entities_and_links(self):
        stats = extract_entities([self.doc], self.matcher)
        self.assertEqual(stats["new_entities"], 5)  # BERT, RAG, SQuAD, F1, Accuracy
        self.assertEqual(stats["new_links"], 5)
        self.assertEqual(
            set(Entity.objects.values_list("normalized_name", flat=True)),
            {"bert", "rag", "squad", "f1", "accuracy"},
        )

    def test_rerun_is_idempotent(self):
        extract_entities([self.doc], self.matcher)
        stats = extract_entities([self.doc], self.matcher)
        self.assertEqual(stats["new_entities"], 0)
        self.assertEqual(stats["new_links"], 0)
        self.assertEqual(DocumentEntity.objects.count(), 5)

    def test_skips_documents_with_no_match(self):
        clean = Document.objects.create(
            source="arxiv", external_id="A1", title="Plain", abstract="nothing here"
        )
        stats = extract_entities([clean], self.matcher)
        self.assertEqual(stats["new_entities"], 0)
        self.assertEqual(stats["new_links"], 0)


class EntitiesEndpointTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.project = make_project()
        self.client.force_authenticate(user=self.project.owner)
        self.docs = [
            Document.objects.create(
                source="openalex", external_id=f"W{i}", title=f"t{i}"
            )
            for i in range(3)
        ]
        for doc in self.docs:
            ProjectDocument.objects.create(project=self.project, document=doc)
        bert = Entity.objects.create(
            type=Entity.Type.METHOD, name="BERT", normalized_name="bert"
        )
        rag = Entity.objects.create(
            type=Entity.Type.METHOD, name="RAG", normalized_name="rag"
        )
        squad = Entity.objects.create(
            type=Entity.Type.DATASET, name="SQuAD", normalized_name="squad"
        )
        # BERT mentioned in 3 docs, RAG in 1, SQuAD in 2
        for doc in self.docs:
            DocumentEntity.objects.create(document=doc, entity=bert)
        DocumentEntity.objects.create(document=self.docs[0], entity=rag)
        DocumentEntity.objects.create(document=self.docs[0], entity=squad)
        DocumentEntity.objects.create(document=self.docs[1], entity=squad)

    def test_returns_entities_ranked_by_document_count(self):
        resp = self.client.get(
            reverse("mapping-entities"), {"project_id": self.project.id}
        )
        self.assertEqual(resp.status_code, 200)
        names = [(e["name"], e["document_count"]) for e in resp.data["entities"]]
        self.assertEqual(names, [("BERT", 3), ("SQuAD", 2), ("RAG", 1)])
        self.assertEqual(resp.data["total"], 3)

    def test_filters_by_type(self):
        resp = self.client.get(
            reverse("mapping-entities"),
            {"project_id": self.project.id, "type": Entity.Type.DATASET},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual([e["name"] for e in resp.data["entities"]], ["SQuAD"])
        self.assertEqual(resp.data["total"], 1)

    def test_invalid_type_returns_400(self):
        resp = self.client.get(
            reverse("mapping-entities"),
            {"project_id": self.project.id, "type": "bogus"},
        )
        self.assertEqual(resp.status_code, 400)

    def test_limit_caps_results(self):
        resp = self.client.get(
            reverse("mapping-entities"),
            {"project_id": self.project.id, "limit": 1},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(resp.data["entities"]), 1)
        self.assertEqual(resp.data["entities"][0]["name"], "BERT")
        self.assertEqual(resp.data["total"], 3)

    def test_invalid_limit_returns_400(self):
        resp = self.client.get(
            reverse("mapping-entities"),
            {"project_id": self.project.id, "limit": "abc"},
        )
        self.assertEqual(resp.status_code, 400)
