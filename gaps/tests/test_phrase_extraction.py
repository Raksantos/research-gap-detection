from __future__ import annotations

from django.test import TestCase

from ingestion.models import Document
from gaps.models import GapEvidence
from gaps.services.phrase_extraction import extract, extract_from_text


PT = GapEvidence.PhraseType


class ExtractFromTextTests(TestCase):
    def test_future_work_basic(self):
        text = "Our method works on small inputs. We leave the extension to large graphs for future work."
        hits = extract_from_text(text)
        types = {pt for pt, _, _ in hits}
        self.assertIn(PT.FUTURE_WORK, types)

    def test_future_research_variant(self):
        text = "We outline several promising future research directions."
        hits = extract_from_text(text)
        # both 'future research' and 'future directions' patterns can fire;
        # we only require at least one FUTURE_WORK hit
        self.assertTrue(any(pt == PT.FUTURE_WORK for pt, _, _ in hits))

    def test_limitation(self):
        text = "We discuss the limitations of our approach in section 5."
        hits = extract_from_text(text)
        self.assertTrue(any(pt == PT.LIMITATION for pt, _, _ in hits))

    def test_underexplored_with_hyphen(self):
        text = "This area is under-explored in the literature."
        hits = extract_from_text(text)
        self.assertTrue(any(pt == PT.UNDEREXPLORED for pt, _, _ in hits))

    def test_underexplored_no_hyphen(self):
        text = "This area is underexplored."
        hits = extract_from_text(text)
        self.assertTrue(any(pt == PT.UNDEREXPLORED for pt, _, _ in hits))

    def test_remains_challenging(self):
        text = "Generalization to new domains remains challenging."
        hits = extract_from_text(text)
        self.assertTrue(any(pt == PT.REMAINS_UNCLEAR for pt, _, _ in hits))

    def test_quote_is_full_sentence(self):
        text = "We trained for 10 epochs. Generalization remains unclear in low-resource settings. Code is available."
        hits = extract_from_text(text)
        sentence = next(q for pt, q, _ in hits if pt == PT.REMAINS_UNCLEAR)
        self.assertIn("Generalization", sentence)
        self.assertNotIn("Code is available", sentence)

    def test_no_hits_on_clean_abstract(self):
        text = "We propose a new transformer variant and evaluate on GLUE."
        self.assertEqual(extract_from_text(text), [])

    def test_empty_text(self):
        self.assertEqual(extract_from_text(""), [])

    def test_no_duplicate_hits_on_same_offset(self):
        # 'future work' alone shouldn't double-count even if a longer pattern
        # also has the same start offset.
        text = "We leave the rest for future work."
        hits = extract_from_text(text)
        future_offsets = [off for pt, _, off in hits if pt == PT.FUTURE_WORK]
        self.assertEqual(len(future_offsets), len(set(future_offsets)))


class ExtractTests(TestCase):
    def test_extract_runs_over_documents(self):
        d1 = Document.objects.create(
            source="x",
            external_id="1",
            title="T1",
            abstract="We leave this for future work.",
        )
        d2 = Document.objects.create(
            source="x",
            external_id="2",
            title="T2",
            abstract="A clean abstract with no signals.",
        )
        d3 = Document.objects.create(
            source="x",
            external_id="3",
            title="T3",
            abstract="",
        )
        hits = extract([d1, d2, d3])
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].document_id, d1.id)
        self.assertEqual(hits[0].phrase_type, PT.FUTURE_WORK)

    def test_skips_documents_with_empty_abstract(self):
        d = Document.objects.create(
            source="x",
            external_id="z",
            title="T",
            abstract="",
        )
        self.assertEqual(extract([d]), [])
