from __future__ import annotations

import traceback

from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from ingestion.models import Document
from mapping.models import MappingJob
from mapping.services.graph import build_cooccurrences


class Command(BaseCommand):
    help = "Build the entity co-occurrence graph from extracted entities."

    def add_arguments(self, parser) -> None:
        parser.add_argument("--source", default=None)
        parser.add_argument("--limit", type=int, default=None)

    def handle(self, *args, **opts) -> None:
        qs = Document.objects.filter(entities__isnull=False).distinct()
        if opts["source"]:
            qs = qs.filter(source=opts["source"])
        if opts["limit"]:
            qs = qs[: opts["limit"]]

        documents = list(qs)
        if not documents:
            raise CommandError("No documents with extracted entities found.")

        job = MappingJob.objects.create(
            status=MappingJob.Status.RUNNING,
            document_filter={"source": opts["source"], "limit": opts["limit"]},
        )
        self.stdout.write(
            f"Building co-occurrences over {len(documents)} documents (job={job.id})…"
        )

        try:
            edges = build_cooccurrences(job, documents)
        except Exception as exc:
            job.status = MappingJob.Status.FAILED
            job.error = f"{exc}\n{traceback.format_exc()}"
            job.finished_at = timezone.now()
            job.save(update_fields=["status", "error", "finished_at"])
            raise CommandError(f"Co-occurrence build failed: {exc}") from exc

        job.status = MappingJob.Status.SUCCESS
        job.finished_at = timezone.now()
        job.save(update_fields=["status", "finished_at"])

        self.stdout.write(
            self.style.SUCCESS(
                f"Done. job={job.id} edges={edges} stats={job.stats}"
            )
        )
