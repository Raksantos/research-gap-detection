from __future__ import annotations

from django.test import SimpleTestCase

from mapping.services.text_utils import (
    build_vectorizer,
    clean_keywords,
    clean_topic_label,
)


class TextUtilsTests(SimpleTestCase):
    """Covers stop-word filtering and clean topic-label construction."""

    def test_clean_keywords_drops_stopword_and_numeric_terms(self):
        """Function-word bigrams and pure numbers are removed; content kept."""
        cleaned = clean_keywords(
            ["any to", "the model", "reinforcement learning", "neural network", "0"]
        )
        self.assertIn("reinforcement learning", cleaned)
        self.assertIn("neural network", cleaned)
        self.assertNotIn("any to", cleaned)
        self.assertNotIn("the model", cleaned)
        self.assertNotIn("0", cleaned)

    def test_clean_topic_label_prefers_content_keywords(self):
        """The label is built from content keywords, not the raw BERTopic name."""
        label = clean_topic_label(
            "0_any_to_model", ["any to", "reinforcement learning"], topic_id=0
        )
        self.assertEqual(label, "Reinforcement Learning")

    def test_clean_topic_label_falls_back_to_topic_id(self):
        """A label with no content terms falls back to ``Topic <id>``."""
        self.assertEqual(clean_topic_label("0_the_a_of", [], topic_id=3), "Topic 3")

    def test_build_vectorizer_excludes_stopwords_and_numbers(self):
        """The shared vectorizer drops stop words and pure-numeric tokens."""
        analyzer = build_vectorizer().build_analyzer()
        tokens = analyzer("the model uses Reinforcement Learning 2024")
        self.assertIn("reinforcement", tokens)
        self.assertNotIn("the", tokens)
        self.assertNotIn("2024", tokens)
