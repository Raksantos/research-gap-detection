from __future__ import annotations

from django.test import SimpleTestCase

from ingestion.fulltext import parse_pdf_bytes, segment_sections


class SegmentSectionsTests(SimpleTestCase):
    """Covers heading-based segmentation of document text."""

    def test_segments_conclusion_and_future_work(self):
        """Conclusion and Future Work are captured; References is a boundary."""
        text = (
            "Introduction\nWe study X.\n"
            "Conclusion\nWe summarize the contributions here.\n"
            "Future Work\nWe leave scaling for future work.\n"
            "References\n[1] some reference.\n"
        )
        sections = segment_sections(text)
        self.assertIn("summarize", sections.get("conclusion", "").lower())
        self.assertIn("scaling", sections.get("future_work", "").lower())
        self.assertNotIn("[1]", sections.get("future_work", ""))

    def test_empty_text_returns_empty(self):
        """No text yields no sections."""
        self.assertEqual(segment_sections(""), {})


class ParsePdfBytesTests(SimpleTestCase):
    """Covers PyMuPDF text extraction and section parsing from PDF bytes."""

    def test_parses_text_and_sections_from_generated_pdf(self):
        """A generated PDF round-trips into text and a conclusion section."""
        import pymupdf

        document = pymupdf.open()
        page = document.new_page()
        lines = [
            "Conclusion",
            "We summarize the contributions here.",
            "Future Work",
            "We leave scaling for future work.",
            "References",
            "[1] some reference.",
        ]
        y = 72
        for line in lines:
            page.insert_text((72, y), line)
            y += 18
        data = document.tobytes()
        document.close()

        text, sections = parse_pdf_bytes(data)
        self.assertIn("Conclusion", text)
        self.assertIn("scaling", sections.get("future_work", "").lower())
