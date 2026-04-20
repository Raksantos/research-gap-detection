from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from django.db import transaction
from django.utils import timezone

from ingestion.models import Document
from mapping.models import Cluster, DocumentCluster, DocumentEmbedding, MappingJob
from mapping.services.embed import document_text

log = logging.getLogger(__name__)

NOISE_TOPIC = -1
DEFAULT_TOP_KEYWORDS = 10
DEFAULT_MIN_TOPIC_SIZE = 5


@dataclass(slots=True)
class TopicInfo:
    topic_id: int
    label: str
    keywords: list[str]
    size: int


@dataclass(slots=True)
class ClusteringResult:
    topic_per_doc: list[int]
    topics: dict[int, TopicInfo] = field(default_factory=dict)
    probabilities: list[float] | None = None


class Clusterer(Protocol):
    def fit(
        self,
        texts: Sequence[str],
        embeddings: Sequence[Sequence[float]],
    ) -> ClusteringResult: ...


class BERTopicClusterer:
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
        import numpy as np
        from bertopic import BERTopic

        model = BERTopic(
            min_topic_size=self.min_topic_size,
            top_n_words=self.top_n_words,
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
            keywords = [w for w, _ in terms if isinstance(w, str)]
            topic_info[topic_id] = TopicInfo(
                topic_id=topic_id,
                label=str(row.Name),
                keywords=keywords,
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
        memberships.append(
            DocumentCluster(document=doc, cluster=cluster, score=1.0)
        )
    DocumentCluster.objects.bulk_create(memberships)

    noise_count = sum(1 for t in result.topic_per_doc if t == NOISE_TOPIC)
    job.stats = {
        **(job.stats or {}),
        "clusters": len(clusters),
        "clustered_documents": len(memberships),
        "noise_documents": noise_count,
    }
    job.status = MappingJob.Status.SUCCESS
    job.finished_at = timezone.now()
    job.save(update_fields=["stats", "status", "finished_at"])

    return list(clusters.values())
