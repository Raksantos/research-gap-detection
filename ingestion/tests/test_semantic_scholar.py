from __future__ import annotations

from unittest.mock import patch

import httpx
from django.test import SimpleTestCase

from ingestion.connectors.semantic_scholar import SemanticScholarConnector

SAMPLE_RESPONSE = {
    "total": 2,
    "offset": 0,
    "data": [
        {
            "paperId": "abc123",
            "title": "A Study of Research Gaps",
            "abstract": "Research   gaps matter .",
            "year": 2024,
            "url": "https://www.semanticscholar.org/paper/abc123",
            "externalIds": {"DOI": "https://doi.org/10.1/XYZ", "ArXiv": "2401.00001"},
            "authors": [
                {"authorId": "1", "name": "Jane Doe"},
                {"authorId": "2", "name": "John Smith"},
            ],
            "fieldsOfStudy": ["Computer Science", "Computer Science", "Linguistics"],
        },
        {"paperId": "no-title", "title": None},
    ],
}


_RealClient = httpx.Client


def _client_factory(captured: dict | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if captured is not None:
            captured["x-api-key"] = request.headers.get("x-api-key")
        return httpx.Response(200, json=SAMPLE_RESPONSE)

    transport = httpx.MockTransport(handler)

    def fake_client(*args, **kwargs):
        kwargs.pop("timeout", None)
        headers = kwargs.pop("headers", None)
        return _RealClient(transport=transport, headers=headers)

    return fake_client


class SemanticScholarConnectorTests(SimpleTestCase):
    def test_search_normalizes_and_filters_unusable(self):
        with patch(
            "ingestion.connectors.semantic_scholar.httpx.Client",
            side_effect=_client_factory(),
        ):
            docs = SemanticScholarConnector().search("research gaps", limit=5)

        self.assertEqual(len(docs), 1)
        d = docs[0]
        self.assertEqual(d.source, "semantic_scholar")
        self.assertEqual(d.external_id, "abc123")
        self.assertEqual(d.doi, "10.1/xyz")
        self.assertEqual(d.year, 2024)
        self.assertEqual(d.authors, ["Jane Doe", "John Smith"])
        self.assertEqual(d.abstract, "Research gaps matter .")
        self.assertEqual(d.url, "https://www.semanticscholar.org/paper/abc123")
        # fieldsOfStudy deduped, order preserved.
        self.assertEqual(d.keywords, ["Computer Science", "Linguistics"])

    def test_normalize_handles_missing_fields(self):
        conn = SemanticScholarConnector()
        doc = conn.normalize(
            {"paperId": "p9", "title": "Hello", "authors": None, "externalIds": None}
        )
        assert doc is not None
        self.assertEqual(doc.authors, [])
        self.assertEqual(doc.keywords, [])
        self.assertIsNone(doc.doi)

    def test_api_key_sent_as_header_when_present(self):
        captured: dict = {}
        with patch(
            "ingestion.connectors.semantic_scholar.httpx.Client",
            side_effect=_client_factory(captured),
        ):
            SemanticScholarConnector(api_key="secret").search("q", limit=1)
        self.assertEqual(captured["x-api-key"], "secret")
