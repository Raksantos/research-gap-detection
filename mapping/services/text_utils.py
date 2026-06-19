"""Text-normalization helpers for topic modeling and correlation labels.

The mapping pipeline derives topic names and keyword lists from a BERTopic
c-TF-IDF count vectorizer. With the short built-in scikit-learn English
stop-word list and a ``(1, 2)`` n-gram range applied to brief abstracts,
function-word bigrams (for example ``"any to"``) leak into the generated topic
names and keyword lists, producing labels such as ``"0_any_to_model"`` instead
of meaningful terms such as ``"Reinforcement Learning"``.

This module centralizes an extended stop-word set, a content-only token
pattern, a shared vectorizer factory used before n-grams are built, and helpers
that turn raw BERTopic output into clean, human-readable labels and keywords.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache

DOMAIN_STOPWORDS: frozenset[str] = frozenset(
    {
        "approach",
        "approaches",
        "method",
        "methods",
        "model",
        "models",
        "result",
        "results",
        "paper",
        "papers",
        "study",
        "studies",
        "propose",
        "proposed",
        "proposes",
        "present",
        "presents",
        "presented",
        "use",
        "used",
        "using",
        "uses",
        "based",
        "show",
        "shows",
        "shown",
        "also",
        "however",
        "thus",
        "therefore",
        "via",
        "toward",
        "towards",
        "novel",
        "new",
        "work",
        "works",
        "experiment",
        "experiments",
        "experimental",
        "performance",
        "state",
        "art",
        "any",
        "many",
        "various",
        "different",
        "several",
        "given",
        "find",
        "found",
        "achieve",
        "achieves",
        "achieved",
        "demonstrate",
        "demonstrates",
        "demonstrated",
    }
)
"""Generic academic filler words removed in addition to the English stop list."""

CONTENT_TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z-]+\b"
"""Token pattern that keeps alphabetic terms of length >= 2 and drops pure numbers."""

_TERM_SPLIT = re.compile(r"[\s/_]+")


@lru_cache(maxsize=1)
def _all_stopwords() -> frozenset[str]:
    """Return the union of scikit-learn's English stop words and the domain set.

    Returns:
        A frozen set of lower-cased stop words, cached after the first call.

    Raises:
        ImportError: If scikit-learn is not installed.
    """
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    return frozenset(ENGLISH_STOP_WORDS) | DOMAIN_STOPWORDS


def build_vectorizer(ngram_range: tuple[int, int] = (1, 2), min_df: int = 1):
    """Build a ``CountVectorizer`` configured for clean topic representations.

    The vectorizer removes the extended stop-word set before n-grams are formed
    and uses a content-only token pattern so single characters and pure numbers
    never reach the c-TF-IDF representation.

    Args:
        ngram_range: Inclusive ``(min_n, max_n)`` word n-gram range.
        min_df: Minimum document frequency for a term to be kept.

    Returns:
        A configured ``sklearn.feature_extraction.text.CountVectorizer``.

    Raises:
        ImportError: If scikit-learn is not installed.
    """
    from sklearn.feature_extraction.text import CountVectorizer

    return CountVectorizer(
        stop_words=sorted(_all_stopwords()),
        ngram_range=ngram_range,
        min_df=min_df,
        token_pattern=CONTENT_TOKEN_PATTERN,
    )


def _is_content_term(term: str) -> bool:
    """Return whether a term has at least one token and no stop-word tokens.

    Args:
        term: A candidate unigram or multi-word term.

    Returns:
        ``True`` when every token is alphabetic, longer than one character, and
        absent from the stop-word set; ``False`` otherwise.
    """
    tokens = [t for t in _TERM_SPLIT.split(term.strip().lower()) if t]
    if not tokens:
        return False
    stop = _all_stopwords()
    return all(len(t) > 1 and not t.isdigit() and t not in stop for t in tokens)


def clean_keywords(keywords: Sequence[str], max_keywords: int = 10) -> list[str]:
    """Filter BERTopic keywords down to deduplicated content terms.

    Args:
        keywords: Raw keyword strings (unigrams or bigrams) from the topic model.
        max_keywords: Maximum number of keywords to keep, preserving order.

    Returns:
        A list of lower-cased, deduplicated keywords that contain no stop words.
    """
    seen: set[str] = set()
    cleaned: list[str] = []
    for keyword in keywords:
        if not isinstance(keyword, str):
            continue
        term = " ".join(t for t in _TERM_SPLIT.split(keyword.strip().lower()) if t)
        if not term or term in seen or not _is_content_term(term):
            continue
        seen.add(term)
        cleaned.append(term)
        if len(cleaned) >= max_keywords:
            break
    return cleaned


def clean_topic_label(
    name: str,
    keywords: Sequence[str],
    *,
    topic_id: int | None = None,
    max_terms: int = 3,
) -> str:
    """Build a human-readable topic label from clean keywords.

    The raw BERTopic ``Name`` (for example ``"0_any_to_model"``) is only used as
    a fallback after stripping the numeric prefix and stop words; the primary
    source is the cleaned keyword list so labels read like ``"Reinforcement
    Learning"`` rather than function-word noise.

    Args:
        name: Raw BERTopic topic name.
        keywords: Raw keyword strings for the topic.
        topic_id: Optional topic id used to build a final ``"Topic <id>"`` label.
        max_terms: Maximum number of terms to join into the label.

    Returns:
        A title-cased label string; ``"Topic <id>"`` or ``"Unlabeled topic"``
        when no content terms are available.
    """
    cleaned = clean_keywords(keywords, max_keywords=max_terms)
    if cleaned:
        return ", ".join(term.title() for term in cleaned[:max_terms])

    parts = [p for p in _TERM_SPLIT.split(str(name)) if p]
    if parts and parts[0].isdigit():
        parts = parts[1:]
    content = [p for p in parts if _is_content_term(p)]
    if content:
        return " ".join(p.title() for p in content[:max_terms])

    if topic_id is not None:
        return f"Topic {topic_id}"
    return "Unlabeled topic"
