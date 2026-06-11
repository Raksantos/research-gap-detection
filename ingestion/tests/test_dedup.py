from django.test import SimpleTestCase

from ingestion.dedup import deduplicate
from ingestion.normalization import NormalizedDocument


def _doc(**kwargs) -> NormalizedDocument:
    defaults = dict(
        source="openalex",
        external_id="x",
        title="Title",
        abstract=None,
        authors=[],
        year=None,
        doi=None,
        keywords=[],
        url=None,
    )
    defaults.update(kwargs)
    return NormalizedDocument(**defaults)


class DedupTests(SimpleTestCase):
    def test_dedup_by_doi(self):
        a = _doc(external_id="a", title="A", doi="10.1/x", abstract="")
        b = _doc(
            external_id="b",
            source="arxiv",
            title="A different-looking title",
            doi="10.1/x",
            abstract="longer abstract here and here",
        )
        out = deduplicate([a, b])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].abstract, "longer abstract here and here")

    def test_merge_keeps_max_citation_count(self):
        a = _doc(external_id="a", title="A", doi="10.1/x", citation_count=12)
        b = _doc(
            external_id="b",
            source="arxiv",
            title="A",
            doi="10.1/x",
            citation_count=200,
        )
        out = deduplicate([a, b])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].citation_count, 200)

    def test_merge_citation_count_none_when_neither_reports(self):
        a = _doc(external_id="a", title="A", doi="10.1/x", citation_count=None)
        b = _doc(external_id="b", source="arxiv", title="A", doi="10.1/x")
        out = deduplicate([a, b])
        self.assertEqual(len(out), 1)
        self.assertIsNone(out[0].citation_count)

    def test_dedup_by_exact_title_after_normalization(self):
        a = _doc(external_id="a", title="Neural Networks for NLP!")
        b = _doc(external_id="b", source="arxiv", title="neural networks for nlp")
        out = deduplicate([a, b])
        self.assertEqual(len(out), 1)

    def test_dedup_by_fuzzy_title_with_author_overlap(self):
        a = _doc(
            external_id="a",
            title="Deep Learning Approaches for Research Gap Detection",
            authors=["Silva, Rodrigo", "Doe, Jane"],
            year=2024,
        )
        b = _doc(
            external_id="b",
            source="arxiv",
            title="Deep Learning Approaches for Research-Gap Detection in Literature",
            authors=["Rodrigo Silva"],
            year=2024,
        )
        out = deduplicate([a, b])
        self.assertEqual(len(out), 1)

    def test_dedup_keeps_distinct_dois(self):
        a = _doc(
            external_id="a", title="Same Title", doi="10.1/a", authors=["X"], year=2024
        )
        b = _doc(
            external_id="b", title="Same Title", doi="10.1/b", authors=["X"], year=2024
        )
        out = deduplicate([a, b])
        self.assertEqual(len(out), 2)
