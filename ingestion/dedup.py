from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from rapidfuzz import fuzz, utils as rf_utils

from ingestion.normalization import NormalizedDocument, title_key

DEFAULT_TITLE_RATIO = 92


def _author_last_name(author: str) -> str:
    author = author.strip()
    if "," in author:
        return author.split(",", 1)[0].strip().lower()
    parts = author.split()
    return parts[-1].lower() if parts else ""


def _author_overlap(a: list[str], b: list[str]) -> int:
    last_a = {_author_last_name(x) for x in a if x}
    last_b = {_author_last_name(x) for x in b if x}
    return len((last_a & last_b) - {""})


def _score_doc(doc: NormalizedDocument) -> tuple[int, int, int]:
    return (
        1 if doc.doi else 0,
        len(doc.abstract or ""),
        len(doc.authors),
    )


def _merge(
    primary: NormalizedDocument, other: NormalizedDocument
) -> NormalizedDocument:
    if _score_doc(other) > _score_doc(primary):
        primary, other = other, primary
    merged_keywords = list(dict.fromkeys([*primary.keywords, *other.keywords]))
    merged_authors = primary.authors or other.authors
    return replace(
        primary,
        abstract=primary.abstract or other.abstract,
        authors=merged_authors,
        year=primary.year or other.year,
        doi=primary.doi or other.doi,
        keywords=merged_keywords,
        citation_count=_max_citations(primary.citation_count, other.citation_count),
    )


def _max_citations(a: int | None, b: int | None) -> int | None:
    """Keep the higher citation count across merged duplicates; None if neither
    source reported one."""
    counts = [c for c in (a, b) if c is not None]
    return max(counts) if counts else None


def deduplicate(
    docs: list[NormalizedDocument],
    *,
    title_ratio_threshold: int = DEFAULT_TITLE_RATIO,
) -> list[NormalizedDocument]:
    """Three-layer dedup: DOI exact → normalized-title exact → fuzzy title+author."""
    by_doi: dict[str, NormalizedDocument] = {}
    no_doi: list[NormalizedDocument] = []

    for doc in docs:
        if doc.doi:
            existing = by_doi.get(doc.doi)
            by_doi[doc.doi] = _merge(existing, doc) if existing else doc
        else:
            no_doi.append(doc)

    by_title: dict[str, NormalizedDocument] = {}
    fuzzy_pool: list[NormalizedDocument] = []
    for doc in no_doi:
        tkey = title_key(doc.title)
        if not tkey:
            fuzzy_pool.append(doc)
            continue
        existing = by_title.get(tkey)
        by_title[tkey] = _merge(existing, doc) if existing else doc

    survivors: list[NormalizedDocument] = list(by_doi.values()) + list(
        by_title.values()
    )

    # Block fuzzy candidates by (year, first-author-last-name) to avoid O(n^2).
    blocks: dict[tuple[int | None, str], list[int]] = defaultdict(list)
    for idx, doc in enumerate(survivors):
        first_author_last = _author_last_name(doc.authors[0]) if doc.authors else ""
        blocks[(doc.year, first_author_last)].append(idx)

    merged_out: list[NormalizedDocument | None] = list(survivors)

    for indices in blocks.values():
        for i_pos, i in enumerate(indices):
            if merged_out[i] is None:
                continue
            for j in indices[i_pos + 1 :]:
                if merged_out[j] is None:
                    continue
                a = merged_out[i]
                b = merged_out[j]
                assert a is not None and b is not None
                if a.doi and b.doi and a.doi != b.doi:
                    continue  # distinct DOIs are distinct works
                ratio = fuzz.token_set_ratio(
                    a.title, b.title, processor=rf_utils.default_process
                )
                if (
                    ratio >= title_ratio_threshold
                    and _author_overlap(a.authors, b.authors) >= 1
                ):
                    merged_out[i] = _merge(a, b)
                    merged_out[j] = None

    # Append anything that had no title key (rare: empty/whitespace title) unchanged.
    return [d for d in merged_out if d is not None] + fuzzy_pool
