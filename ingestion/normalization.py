from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

DOI_PREFIX_RE = re.compile(r"^(?:https?://)?(?:dx\.)?doi\.org/", re.IGNORECASE)
DOI_VALID_RE = re.compile(r"^10\.\d+/\S+$")
WHITESPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class NormalizedDocument:
    source: str
    external_id: str
    title: str
    abstract: str | None = None
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    keywords: list[str] = field(default_factory=list)
    url: str | None = None
    # Citation count from the source, when available (paper Section III.B lists
    # citation metadata as an observation). None means the source does not expose
    # it (e.g. arXiv, ACL Anthology), which is kept distinct from a real zero.
    citation_count: int | None = None


def clean_text(value: str | None) -> str | None:
    if not value:
        return None
    value = unicodedata.normalize("NFKC", value)
    value = WHITESPACE_RE.sub(" ", value).strip()
    return value or None


def normalize_doi(value: str | None) -> str | None:
    if not value:
        return None
    doi = DOI_PREFIX_RE.sub("", value.strip()).lower()
    return doi if DOI_VALID_RE.match(doi) else None


def normalize_title(value: str | None) -> str | None:
    return clean_text(value)


def title_key(value: str | None) -> str:
    """Aggressive normalization used for exact-title dedup matching."""
    cleaned = clean_text(value) or ""
    cleaned = cleaned.lower()
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        k = v.lower()
        if k and k not in seen:
            seen.add(k)
            out.append(v)
    return out
