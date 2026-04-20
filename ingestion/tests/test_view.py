from __future__ import annotations

from unittest.mock import patch

from django.test import TestCase
from django.urls import reverse

from ingestion.models import Document
from ingestion.normalization import NormalizedDocument


class SearchViewTests(TestCase):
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
        ):
            resp = self.client.post(
                reverse("ingestion-search"),
                data={"query": "research gaps", "limit": 10},
                content_type="application/json",
            )

        assert resp.status_code == 200, resp.content
        data = resp.json()
        assert len(data["documents"]) == 1
        assert data["persisted"] == 1
        assert Document.objects.filter(doi="10.1/xyz").exists()

    def test_search_validates_query(self):
        resp = self.client.post(
            reverse("ingestion-search"),
            data={"query": ""},
            content_type="application/json",
        )
        assert resp.status_code == 400
