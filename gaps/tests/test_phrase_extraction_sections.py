from __future__ import annotations

from django.test import TestCase

from gaps.services.phrase_extraction import extract, section_text_for
from ingestion.models import Document


class SectionAwareExtractionTests(TestCase):
    """Covers conclusion-aware phrase extraction with abstract fallback."""

    def test_extracts_from_conclusion_section_when_present(self):
        """A future-work phrase in the conclusion is found even if the abstract is silent."""
        doc = Document.objects.create(
            source="arxiv",
            external_id="sec-1",
            title="t",
            abstract="A plain abstract with no signal.",
            sections={"conclusion": "We leave the scaling problem for future work."},
        )
        hits = extract([doc])
        self.assertTrue(any(h.phrase_type == "future_work" for h in hits))

    def test_falls_back_to_abstract_without_sections(self):
        """Without parsed sections the abstract is mined, preserving old behavior."""
        doc = Document.objects.create(
            source="arxiv",
            external_id="sec-2",
            title="t",
            abstract="Future work: combine the two methods.",
        )
        self.assertIn("Future work", section_text_for(doc))
        hits = extract([doc])
        self.assertTrue(any(h.phrase_type == "future_work" for h in hits))
