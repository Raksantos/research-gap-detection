from __future__ import annotations

from django.test import SimpleTestCase

from ingestion.connectors.acl_anthology import AclAnthologyConnector


class _StubName:
    def __init__(self, full: str) -> None:
        self._full = full

    def as_full(self) -> str:
        return self._full


class _StubSpec:
    def __init__(self, full: str) -> None:
        self.name = _StubName(full)


class _StubMarkup:
    def __init__(self, text: str) -> None:
        self._text = text

    def as_text(self) -> str:
        return self._text


class _StubPaper:
    def __init__(
        self,
        *,
        full_id,
        title,
        abstract=None,
        authors=(),
        year=None,
        doi=None,
        web_url=None,
        venue_ids=(),
    ) -> None:
        self.full_id = full_id
        self.title = _StubMarkup(title) if title is not None else None
        self.abstract = _StubMarkup(abstract) if abstract is not None else None
        self.authors = [_StubSpec(a) for a in authors]
        self.year = year
        self.doi = doi
        self.web_url = web_url
        self.venue_ids = list(venue_ids)


class _StubAnthology:
    def __init__(self, papers) -> None:
        self._papers = list(papers)

    def papers(self):
        return iter(self._papers)


def _connector(papers) -> AclAnthologyConnector:
    return AclAnthologyConnector(anthology=_StubAnthology(papers))


class AclAnthologyConnectorTests(SimpleTestCase):
    def test_search_keyword_matches_and_normalizes(self):
        papers = [
            _StubPaper(
                full_id="2024.acl-long.1",
                title="A Study of Research Gaps",
                abstract="We explore research gaps in NLP.",
                authors=["Jane Doe", "John Smith"],
                year="2024",
                doi="https://doi.org/10.1/XYZ",
                web_url="https://aclanthology.org/2024.acl-long.1/",
                venue_ids=["acl", "acl"],
            ),
            _StubPaper(
                full_id="2023.emnlp-main.5",
                title="Unrelated Work on Compilers",
                abstract="Nothing to see here.",
                authors=["Alan Turing"],
                year="2023",
            ),
        ]
        docs = _connector(papers).search("research gaps", limit=10)

        self.assertEqual(len(docs), 1)
        d = docs[0]
        self.assertEqual(d.source, "acl_anthology")
        self.assertEqual(d.external_id, "2024.acl-long.1")
        self.assertEqual(d.doi, "10.1/xyz")
        self.assertEqual(d.year, 2024)
        self.assertEqual(d.authors, ["Jane Doe", "John Smith"])
        self.assertEqual(d.keywords, ["acl"])
        self.assertEqual(d.url, "https://aclanthology.org/2024.acl-long.1/")

    def test_limit_is_respected(self):
        papers = [
            _StubPaper(full_id=f"2024.acl-long.{i}", title="research gaps here")
            for i in range(5)
        ]
        docs = _connector(papers).search("research", limit=2)
        self.assertEqual(len(docs), 2)

    def test_normalize_drops_paper_without_title(self):
        conn = _connector([])
        self.assertIsNone(
            conn.normalize(_StubPaper(full_id="x.1", title=None))
        )
        self.assertIsNone(
            conn.normalize(_StubPaper(full_id=None, title="Has Title"))
        )
