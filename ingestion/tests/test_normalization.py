from django.test import SimpleTestCase

from ingestion.normalization import (
    clean_text,
    dedupe_preserve_order,
    normalize_doi,
    title_key,
)


class NormalizationTests(SimpleTestCase):
    def test_clean_text_collapses_whitespace(self):
        self.assertEqual(clean_text("  hello\n\tworld  "), "hello world")

    def test_clean_text_handles_none(self):
        self.assertIsNone(clean_text(None))
        self.assertIsNone(clean_text("   "))

    def test_normalize_doi_strips_prefix_and_lowercases(self):
        self.assertEqual(normalize_doi("https://doi.org/10.1000/Foo"), "10.1000/foo")
        self.assertEqual(normalize_doi("10.1000/bar"), "10.1000/bar")

    def test_normalize_doi_rejects_invalid(self):
        self.assertIsNone(normalize_doi("not-a-doi"))
        self.assertIsNone(normalize_doi(None))

    def test_title_key_normalizes_punctuation_and_case(self):
        self.assertEqual(title_key("A Study: of X, Y; and Z!"), "a study of x y and z")

    def test_dedupe_preserve_order_is_case_insensitive(self):
        self.assertEqual(
            dedupe_preserve_order(["Foo", "bar", "FOO", "Bar"]), ["Foo", "bar"]
        )
