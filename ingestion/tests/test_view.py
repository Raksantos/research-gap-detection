from __future__ import annotations

from unittest.mock import patch

from django.test import TestCase
from django.urls import reverse
from rest_framework.test import APIClient

from ingestion.models import Document
from ingestion.normalization import NormalizedDocument
from projects.testing import make_project


class SearchViewTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.project = make_project()
        self.client.force_authenticate(user=self.project.owner)

    def test_search_endpoint_persists_documents(self):
        fake_docs = [
            NormalizedDocument(
                source="openalex",
                external_id="https://openalex.org/W1",
                title="A Study of Research Gaps",
                abstract="A" * 200,
                authors=["Jane Doe"],
                year=2024,
                doi="10.1/xyz",
                keywords=["nlp"],
                url="https://openalex.org/W1",
            ),
        ]

        def fake_search(self, query, limit):  # noqa: ARG001
            return fake_docs if self.source_name == "openalex" else []

        with (
            patch(
                "ingestion.connectors.openalex.OpenAlexConnector.search",
                autospec=True,
                side_effect=fake_search,
            ),
            patch(
                "ingestion.connectors.arxiv.ArxivConnector.search",
                autospec=True,
                side_effect=fake_search,
            ),
            patch(
                "ingestion.connectors.semantic_scholar.SemanticScholarConnector.search",
                autospec=True,
                side_effect=fake_search,
            ),
        ):
            resp = self.client.post(
                reverse("ingestion-search"),
                {"project_id": self.project.id, "query": "research gaps", "limit": 10},
                format="json",
            )

        assert resp.status_code == 200, resp.content
        data = resp.data
        assert len(data["documents"]) == 1
        assert data["persisted"] == 1
        doc = Document.objects.get(doi="10.1/xyz")
        assert list(doc.projects.all()) == [self.project]

    def test_persist_writes_and_preserves_citation_count(self):
        from ingestion.services import _persist

        doc = NormalizedDocument(
            source="openalex",
            external_id="W1",
            title="A",
            abstract="x" * 50,
            citation_count=42,
        )
        _persist([doc], self.project)
        stored = Document.objects.get(source="openalex", external_id="W1")
        self.assertEqual(stored.citation_count, 42)

        # A later source that omits citations must not clobber the stored count.
        no_cite = NormalizedDocument(
            source="arxiv", external_id="W1", title="A", citation_count=None
        )
        # Same (source, external_id) key as above to force an update path.
        no_cite.source = "openalex"
        _persist([no_cite], self.project)
        stored.refresh_from_db()
        self.assertEqual(stored.citation_count, 42)

    def test_search_validates_query(self):
        resp = self.client.post(
            reverse("ingestion-search"),
            {"project_id": self.project.id, "query": ""},
            format="json",
        )
        assert resp.status_code == 400
