from __future__ import annotations

import traceback

from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from ingestion.models import Document
from mapping.models import MappingJob
from mapping.services.cluster import (
    DEFAULT_MIN_TOPIC_SIZE,
    DEFAULT_TOP_KEYWORDS,
    BERTopicClusterer,
    cluster_documents,
)


class Command(BaseCommand):
    help = "Cluster ingested documents with BERTopic using stored embeddings."

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--min-topic-size", type=int, default=DEFAULT_MIN_TOPIC_SIZE
        )
        parser.add_argument("--top-n-words", type=int, default=DEFAULT_TOP_KEYWORDS)
        parser.add_argument("--source", default=None)
        parser.add_argument("--limit", type=int, default=None)

    def handle(self, *args, **opts) -> None:
        qs = Document.objects.filter(embedding__isnull=False)
        if opts["source"]:
            qs = qs.filter(source=opts["source"])
        if opts["limit"]:
            qs = qs[: opts["limit"]]

        documents = list(qs)
        if not documents:
            raise CommandError("No documents with embeddings found.")

        job = MappingJob.objects.create(
            status=MappingJob.Status.RUNNING,
            document_filter={"source": opts["source"], "limit": opts["limit"]},
        )
        self.stdout.write(
            f"Clustering {len(documents)} documents (job={job.id})…"
        )

        clusterer = BERTopicClusterer(
            min_topic_size=opts["min_topic_size"],
            top_n_words=opts["top_n_words"],
        )
        try:
            clusters = cluster_documents(job, documents, clusterer)
        except Exception as exc:
            job.status = MappingJob.Status.FAILED
            job.error = f"{exc}\n{traceback.format_exc()}"
            job.finished_at = timezone.now()
            job.save(update_fields=["status", "error", "finished_at"])
            raise CommandError(f"Clustering failed: {exc}") from exc

        job.status = MappingJob.Status.SUCCESS
        job.finished_at = timezone.now()
        job.save(update_fields=["status", "finished_at"])

        self.stdout.write(
            self.style.SUCCESS(
                f"Done. job={job.id} clusters={len(clusters)} stats={job.stats}"
            )
        )
