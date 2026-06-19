from __future__ import annotations

import re
from collections.abc import Iterable
from typing import NamedTuple

from gaps.models import GapEvidence
from ingestion.models import Document


PhraseType = GapEvidence.PhraseType


PHRASE_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    PhraseType.FUTURE_WORK: [
        re.compile(r"\bfuture work\b", re.I),
        re.compile(r"\bwe leave [^.]{1,80}? (?:for|to) future work\b", re.I),
        re.compile(r"\bfuture research\b", re.I),
        re.compile(r"\bfuture directions?\b", re.I),
    ],
    PhraseType.LIMITATION: [
        re.compile(r"\blimitations? of\b", re.I),
        re.compile(r"\bwe acknowledge\b", re.I),
        re.compile(r"\bour approach (?:cannot|fails|does not)\b", re.I),
    ],
    PhraseType.UNDEREXPLORED: [
        re.compile(r"\bunder-?explored\b", re.I),
        re.compile(r"\blittle (?:work|attention) (?:has|have)\b", re.I),
    ],
    PhraseType.REMAINS_UNCLEAR: [
        re.compile(r"\bremains (?:unclear|challenging|an open|open)\b", re.I),
        re.compile(r"\bis still (?:an open|unclear)\b", re.I),
        re.compile(r"\bnot yet (?:been )?", re.I),
    ],
}


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


class PhraseHit(NamedTuple):
    document_id: int
    phrase_type: str
    quote: str
    char_offset: int


def _sentence_for_offset(text: str, offset: int) -> str:
    """Return the sentence in `text` that contains character `offset`."""
    cursor = 0
    for sentence in _SENTENCE_SPLIT.split(text):
        end = cursor + len(sentence)
        if cursor <= offset < end + 1:
            return sentence.strip()
        cursor = end + 1
    return text.strip()


def extract_from_text(text: str) -> list[tuple[str, str, int]]:
    """Extract (phrase_type, quote, char_offset) triples from a single string.

    The `quote` is the full sentence containing the match — useful UX context
    for the user even though only a sub-span actually matched.
    """
    if not text:
        return []
    out: list[tuple[str, str, int]] = []
    seen: set[tuple[str, str]] = set()
    for phrase_type, patterns in PHRASE_PATTERNS.items():
        for pattern in patterns:
            for m in pattern.finditer(text):
                quote = _sentence_for_offset(text, m.start())
                key = (phrase_type, quote)
                if key in seen:
                    continue
                seen.add(key)
                out.append((phrase_type, quote, m.start()))
    return out


_SECTION_KEYS = ("conclusion", "future_work", "discussion", "limitations")


def section_text_for(doc: Document) -> str:
    """Return the best text to mine for gap phrases for a document.

    Prefers the parsed conclusion/future-work/discussion/limitations sections
    (where authors state open problems), appending the abstract so abstract-level
    signals are not lost. Falls back to the abstract alone when no sections were
    parsed, keeping behavior identical for abstract-only corpora.

    Args:
        doc: The document to read.

    Returns:
        The concatenated section text, or the abstract when no sections exist.
    """
    sections = doc.sections or {}
    parts = [sections[key] for key in _SECTION_KEYS if sections.get(key)]
    if not parts:
        return doc.abstract or ""
    if doc.abstract:
        parts.append(doc.abstract)
    return "\n".join(parts)


def extract(documents: Iterable[Document]) -> list[PhraseHit]:
    """Run regex extraction across each document's conclusion/abstract text.

    Args:
        documents: Documents to scan; section text is used when available,
            otherwise the abstract.

    Returns:
        A list of :class:`PhraseHit` for every matched future-work/limitation
        sentence.
    """
    hits: list[PhraseHit] = []
    for doc in documents:
        text = section_text_for(doc)
        if not text:
            continue
        for phrase_type, quote, offset in extract_from_text(text):
            hits.append(
                PhraseHit(
                    document_id=doc.id,
                    phrase_type=phrase_type,
                    quote=quote,
                    char_offset=offset,
                )
            )
    return hits
