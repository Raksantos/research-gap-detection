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
    # Dedupe by (phrase_type, sentence). Multiple patterns within the same
    # phrase_type can match overlapping spans of the same sentence (e.g.
    # "we leave X for future work" matches both the long and short patterns) —
    # those should collapse into a single hit per sentence.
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


def extract(documents: Iterable[Document]) -> list[PhraseHit]:
    """Run regex extraction across each document's abstract."""
    hits: list[PhraseHit] = []
    for doc in documents:
        if not doc.abstract:
            continue
        for phrase_type, quote, offset in extract_from_text(doc.abstract):
            hits.append(
                PhraseHit(
                    document_id=doc.id,
                    phrase_type=phrase_type,
                    quote=quote,
                    char_offset=offset,
                )
            )
    return hits
