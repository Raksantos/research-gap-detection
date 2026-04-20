from __future__ import annotations

from unittest.mock import patch

import httpx
from django.test import SimpleTestCase

from ingestion.connectors import arxiv as arxiv_mod
from ingestion.connectors.arxiv import ArxivConnector

SAMPLE_ATOM = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <title>Gap Detection in Scientific Literature</title>
    <summary>We propose a framework for detecting research gaps in scientific literature using large language models.</summary>
    <published>2024-01-02T00:00:00Z</published>
    <author><name>Alice Nguyen</name></author>
    <author><name>Bob Silva</name></author>
    <category term="cs.CL" />
    <category term="cs.IR" />
    <arxiv:doi>10.9999/arxiv.2401.00001</arxiv:doi>
  </entry>
</feed>
"""


_RealClient = httpx.Client


def _client_factory():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=SAMPLE_ATOM, headers={"content-type": "application/atom+xml"}
        )

    transport = httpx.MockTransport(handler)

    def fake_client(*args, **kwargs):
        kwargs.pop("timeout", None)
        return _RealClient(transport=transport)

    return fake_client


class ArxivConnectorTests(SimpleTestCase):
    def test_search_parses_atom_and_normalizes(self):
        with (
            patch.object(arxiv_mod, "ARXIV_MIN_INTERVAL_S", 0.0),
            patch(
                "ingestion.connectors.arxiv.httpx.Client", side_effect=_client_factory()
            ),
        ):
            docs = ArxivConnector().search("research gaps", limit=1)

        self.assertEqual(len(docs), 1)
        d = docs[0]
        self.assertEqual(d.source, "arxiv")
        self.assertEqual(d.external_id, "http://arxiv.org/abs/2401.00001v1")
        self.assertEqual(d.year, 2024)
        self.assertEqual(d.authors, ["Alice Nguyen", "Bob Silva"])
        self.assertIn("cs.CL", d.keywords)
        self.assertIn("cs.IR", d.keywords)
        self.assertIsNotNone(d.abstract)
        assert d.abstract is not None
        self.assertIn("research gaps", d.abstract.lower())
