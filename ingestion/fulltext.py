"""Best-effort PDF full-text fetching and section segmentation.

Papers expose only an abstract through most metadata APIs, but future-work and
limitation statements usually live in the Conclusion/Discussion sections. This
module downloads a paper PDF (when a URL is available and fetching is enabled),
extracts its text with PyMuPDF, and segments the parts the gap pipeline cares
about. Every step is best-effort: failures degrade to empty results so ingestion
never fails just because a PDF is missing or unreadable.
"""

from __future__ import annotations

import logging
import os
import re

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_BYTES = 15_000_000

SECTION_KEYS = ("conclusion", "future_work", "discussion", "limitations")

_HEADING = re.compile(
    r"(?im)^\s*(?:\d+\.?\s+)?"
    r"(conclusions?|future\s+work|discussion|limitations?|"
    r"references|acknowledge?ments?|appendix)\b.*$"
)


def pdf_fetch_enabled() -> bool:
    """Return whether PDF fetching is enabled (``PDF_FETCH_ENABLED`` != ``0``)."""
    return os.environ.get("PDF_FETCH_ENABLED", "1") != "0"


def _timeout_seconds() -> float:
    """Return the PDF fetch timeout from ``PDF_FETCH_TIMEOUT_SECONDS``."""
    try:
        return float(
            os.environ.get("PDF_FETCH_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)
        )
    except ValueError:
        return DEFAULT_TIMEOUT_SECONDS


def _max_bytes() -> int:
    """Return the maximum PDF size to download from ``PDF_MAX_BYTES``."""
    try:
        return int(os.environ.get("PDF_MAX_BYTES", DEFAULT_MAX_BYTES))
    except ValueError:
        return DEFAULT_MAX_BYTES


def _normalize_heading(heading: str) -> str | None:
    """Map a raw section heading to a canonical key or ``None`` if it is a boundary.

    Args:
        heading: The matched heading text.

    Returns:
        ``"conclusion"``/``"future_work"``/``"discussion"``/``"limitations"`` for
        kept sections, or ``None`` for boundary headings (references, appendix).
    """
    lowered = heading.strip().lower()
    if lowered.startswith("conclusion"):
        return "conclusion"
    if lowered.startswith("future"):
        return "future_work"
    if lowered.startswith("discussion"):
        return "discussion"
    if lowered.startswith("limitation"):
        return "limitations"
    return None


def segment_sections(text: str) -> dict[str, str]:
    """Segment document text into the sections relevant to gap mining.

    Args:
        text: The full document text.

    Returns:
        A mapping of canonical section key to its body text; only the first
        occurrence of each section is kept. Empty when no headings are found.
    """
    if not text:
        return {}
    matches = list(_HEADING.finditer(text))
    sections: dict[str, str] = {}
    for index, match in enumerate(matches):
        key = _normalize_heading(match.group(1))
        if key is None or key in sections:
            continue
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections[key] = body
    return sections


def parse_pdf_bytes(data: bytes) -> tuple[str, dict[str, str]]:
    """Extract text and sections from in-memory PDF bytes.

    Args:
        data: Raw PDF bytes.

    Returns:
        A ``(full_text, sections)`` tuple; ``("", {})`` when parsing fails.

    Raises:
        ImportError: If PyMuPDF is not installed.
    """
    import pymupdf

    try:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            text = "\n".join(page.get_text() for page in document)
    except Exception:
        log.warning("failed to parse PDF bytes (%d bytes)", len(data))
        return "", {}
    return text, segment_sections(text)


def fetch_and_parse(url: str) -> tuple[str, dict[str, str]]:
    """Download a PDF and parse it, best-effort.

    Args:
        url: The PDF URL.

    Returns:
        A ``(full_text, sections)`` tuple; ``("", {})`` when fetching is disabled
        or the download/parse fails or the file is too large.
    """
    if not url or not pdf_fetch_enabled():
        return "", {}

    import httpx

    try:
        with httpx.Client(timeout=_timeout_seconds(), follow_redirects=True) as client:
            response = client.get(url)
            response.raise_for_status()
            data = response.content
    except Exception:
        log.warning("failed to download PDF: %s", url)
        return "", {}

    if len(data) > _max_bytes():
        log.warning("PDF exceeds max bytes (%d): %s", len(data), url)
        return "", {}
    return parse_pdf_bytes(data)


def enrich_documents(documents) -> int:
    """Populate ``full_text``/``sections`` for documents that have a PDF URL.

    Args:
        documents: Iterable of :class:`~ingestion.models.Document` instances.

    Returns:
        The number of documents enriched with newly fetched full text.
    """
    enriched = 0
    for document in documents:
        if document.full_text or not document.pdf_url:
            continue
        full_text, sections = fetch_and_parse(document.pdf_url)
        if not full_text:
            continue
        document.full_text = full_text
        document.sections = sections
        document.save(update_fields=["full_text", "sections", "updated_at"])
        enriched += 1
    return enriched
