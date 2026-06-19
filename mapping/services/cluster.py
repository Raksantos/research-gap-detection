"""Topic clustering over document embeddings using BERTopic.

The clusterer groups documents by their embedding vectors and derives a
human-readable label and keyword list per topic. Stop-word handling and label
construction are delegated to :mod:`mapping.services.text_utils` so generated
labels read like ``"Reinforcement Learning"`` rather than function-word noise.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from django.db import transaction

from ingestion.models import Document
from mapping.models import Cluster, DocumentCluster, DocumentEmbedding, MappingJob
from mapping.services.embed import document_text
from mapping.services.text_utils import (
    build_vectorizer,
    clean_keywords,
    clean_topic_label,
)

log = logging.getLogger(__name__)

NOISE_TOPIC = -1
DEFAULT_TOP_KEYWORDS = 10
DEFAULT_MIN_TOPIC_SIZE = 5


@dataclass(slots=True)
class TopicInfo:
    """A single topic with its label, keywords, and document count."""

    topic_id: int
    label: str
    keywords: list[str]
    size: int


@dataclass(slots=True)
class ClusteringResult:
    """Outcome of a clustering run: per-document assignments and topic metadata."""

    topic_per_doc: list[int]
    topics: dict[int, TopicInfo] = field(default_factory=dict)
    probabilities: list[float] | None = None


class Clusterer(Protocol):
    """Protocol implemented by clustering backends used by the mapping pipeline."""

    def fit(
        self,
        texts: Sequence[str],
        embeddings: Sequence[Sequence[float]],
    ) -> ClusteringResult: ...


class BERTopicClusterer:
    """Clusterer backed by BERTopic over precomputed embeddings."""

    def __init__(
        self,
        min_topic_size: int = DEFAULT_MIN_TOPIC_SIZE,
        top_n_words: int = DEFAULT_TOP_KEYWORDS,
    ) -> None:
        self.min_topic_size = min_topic_size
        self.top_n_words = top_n_words

    def fit(
        self,
        texts: Sequence[str],
        embeddings: Sequence[Sequence[float]],
    ) -> ClusteringResult:
        """Cluster documents and derive clean labels and keywords per topic.

        Topic labels and keywords come from a c-TF-IDF count over each cluster's
        documents. The vectorizer from :func:`build_vectorizer` removes stop
        words before n-grams are formed; this only shapes the topic
        representation, not the embedding-based clustering itself.

        Args:
            texts: Document texts aligned with ``embeddings`` by index.
            embeddings: Embedding vectors aligned with ``texts`` by index.

        Returns:
            A :class:`ClusteringResult` with per-document topic assignments and
            cleaned topic metadata.

        Raises:
            ImportError: If BERTopic, numpy, or scikit-learn is not installed.
        """
        import numpy as np
        from bertopic import BERTopic

        vectorizer = build_vectorizer(ngram_range=(1, 2))
        model = BERTopic(
            min_topic_size=self.min_topic_size,
            top_n_words=self.top_n_words,
            vectorizer_model=vectorizer,
            calculate_probabilities=False,
            verbose=False,
        )
        topics, _ = model.fit_transform(list(texts), np.array(embeddings))

        topic_info: dict[int, TopicInfo] = {}
        for row in model.get_topic_info().itertuples():
            topic_id = int(row.Topic)
            if topic_id == NOISE_TOPIC:
                continue
            terms = model.get_topic(topic_id) or []
            raw_keywords = [w for w, _ in terms if isinstance(w, str)]
            topic_info[topic_id] = TopicInfo(
                topic_id=topic_id,
                label=clean_topic_label(str(row.Name), raw_keywords, topic_id=topic_id),
                keywords=clean_keywords(raw_keywords),
                size=int(row.Count),
            )

        return ClusteringResult(
            topic_per_doc=[int(t) for t in topics],
            topics=topic_info,
        )


def cluster_documents(
    job: MappingJob,
    documents: Sequence[Document],
    clusterer: Clusterer,
) -> list[Cluster]:
    """Cluster a job's documents and persist the resulting topics.

    Args:
        job: The mapping job that owns the produced clusters.
        documents: Documents to cluster; each must have a stored embedding.
        clusterer: The clustering backend to run.

    Returns:
        The list of persisted :class:`Cluster` rows.

    Raises:
        ValueError: If ``documents`` is empty or any document lacks an embedding.
        RuntimeError: If the clusterer returns a mismatched number of assignments.
    """
    if not documents:
        raise ValueError("no documents to cluster")

    embeddings_by_doc = {
        e.document_id: e.vector
        for e in DocumentEmbedding.objects.filter(document__in=documents)
    }
    missing = [d.id for d in documents if d.id not in embeddings_by_doc]
    if missing:
        raise ValueError(
            f"missing embeddings for {len(missing)} document(s): {missing[:5]}…"
        )

    texts = [document_text(d) for d in documents]
    embeddings = [embeddings_by_doc[d.id] for d in documents]

    result = clusterer.fit(texts, embeddings)
    if len(result.topic_per_doc) != len(documents):
        raise RuntimeError(
            f"clusterer returned {len(result.topic_per_doc)} assignments "
            f"for {len(documents)} documents"
        )

    return _persist(job, documents, result)


@transaction.atomic
def _persist(
    job: MappingJob,
    documents: Sequence[Document],
    result: ClusteringResult,
) -> list[Cluster]:
    """Persist clusters and document memberships for a clustering result.

    Args:
        job: The mapping job that owns the clusters.
        documents: Documents aligned with ``result.topic_per_doc`` by index.
        result: The clustering result to persist.

    Returns:
        The list of created :class:`Cluster` rows.
    """
    clusters: dict[int, Cluster] = {}
    for info in result.topics.values():
        clusters[info.topic_id] = Cluster.objects.create(
            job=job,
            label=info.label,
            keywords=info.keywords,
            size=info.size,
        )

    memberships: list[DocumentCluster] = []
    for doc, topic_id in zip(documents, result.topic_per_doc, strict=True):
        cluster = clusters.get(topic_id)
        if cluster is None:
            continue
        memberships.append(DocumentCluster(document=doc, cluster=cluster, score=1.0))
    DocumentCluster.objects.bulk_create(memberships)

    noise_count = sum(1 for t in result.topic_per_doc if t == NOISE_TOPIC)
    job.stats = {
        **(job.stats or {}),
        "clusters": len(clusters),
        "clustered_documents": len(memberships),
        "noise_documents": noise_count,
    }
    job.save(update_fields=["stats"])

    return list(clusters.values())
