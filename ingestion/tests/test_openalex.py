from __future__ import annotations

from unittest.mock import patch

import httpx
from django.test import SimpleTestCase

from ingestion.connectors.openalex import OpenAlexConnector

SAMPLE_RESPONSE = {
    "meta": {"next_cursor": None},
    "results": [
        {
            "id": "https://openalex.org/W1",
            "doi": "https://doi.org/10.1/XYZ",
            "title": "A Study of Research Gaps",
            "display_name": "A Study of Research Gaps",
            "publication_year": 2024,
            "cited_by_count": 137,
            "abstract_inverted_index": {
                "Research": [0],
                "gaps": [1],
                "matter": [2],
                ".": [3],
            },
            "authorships": [
                {"author": {"display_name": "Jane Doe"}},
                {"author": {"display_name": "John Smith"}},
            ],
            "concepts": [
                {
                    "display_name": "Natural Language Processing",
                    "level": 1,
                    "score": 0.9,
                },
                {"display_name": "Thermodynamics", "level": 1, "score": 0.05},
                {"display_name": "Deep Learning", "level": 2, "score": 0.8},
            ],
        },
        {"id": "https://openalex.org/W2", "title": None},
    ],
}


_RealClient = httpx.Client


def _client_factory():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=SAMPLE_RESPONSE)

    transport = httpx.MockTransport(handler)

    def fake_client(*args, **kwargs):
        kwargs.pop("timeout", None)
        return _RealClient(transport=transport)

    return fake_client


class OpenAlexConnectorTests(SimpleTestCase):
    def test_search_normalizes_and_filters_unusable(self):
        with patch(
            "ingestion.connectors.openalex.httpx.Client",
            side_effect=_client_factory(),
        ):
            docs = OpenAlexConnector(mailto="test@example.com").search(
                "research gaps", limit=5
            )

        self.assertEqual(len(docs), 1)
        d = docs[0]
        self.assertEqual(d.source, "openalex")
        self.assertEqual(d.external_id, "https://openalex.org/W1")
        self.assertEqual(d.doi, "10.1/xyz")
        self.assertEqual(d.year, 2024)
        self.assertEqual(d.authors, ["Jane Doe", "John Smith"])
        self.assertIn("Natural Language Processing", d.keywords)
        self.assertNotIn("Thermodynamics", d.keywords)
        self.assertIn("Deep Learning", d.keywords)
        self.assertEqual(d.abstract, "Research gaps matter .")
        self.assertEqual(d.citation_count, 137)

    def test_normalize_handles_empty_concepts(self):
        conn = OpenAlexConnector()
        doc = conn.normalize(
            {"id": "W9", "title": "Hello", "concepts": None, "authorships": None}
        )
        assert doc is not None
        self.assertEqual(doc.keywords, [])
        self.assertEqual(doc.authors, [])
        # No cited_by_count in payload -> None, distinct from a real zero.
        self.assertIsNone(doc.citation_count)
