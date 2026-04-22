from __future__ import annotations

from django.core.management.base import BaseCommand

from mapping.models import MappingJob
from mapping.services.cluster import (
    DEFAULT_MIN_TOPIC_SIZE,
    DEFAULT_TOP_KEYWORDS,
)
from mapping.services.embed import DEFAULT_MODEL
from mapping.tasks import run_mapping_job


class Command(BaseCommand):
    help = (
        "Run the Research Space Mapping Agent over a document slice. "
        "Creates a MappingJob and dispatches the Celery task."
    )

    def add_arguments(self, parser) -> None:
        parser.add_argument("--source", default=None)
        parser.add_argument("--limit", type=int, default=None)
        parser.add_argument("--model", default=DEFAULT_MODEL)
        parser.add_argument(
            "--min-topic-size", type=int, default=DEFAULT_MIN_TOPIC_SIZE
        )
        parser.add_argument("--top-n-words", type=int, default=DEFAULT_TOP_KEYWORDS)
        parser.add_argument(
            "--sync",
            action="store_true",
            help="Execute the task locally (apply) instead of enqueueing.",
        )

    def handle(self, *args, **opts) -> None:
        job = MappingJob.objects.create(
            status=MappingJob.Status.PENDING,
            document_filter={
                "source": opts["source"],
                "limit": opts["limit"],
            },
        )
        self.stdout.write(f"Created MappingJob(id={job.id}).")

        kwargs = {
            "job_id": job.id,
            "model_name": opts["model"],
            "min_topic_size": opts["min_topic_size"],
            "top_n_words": opts["top_n_words"],
        }
        if opts["sync"]:
            run_mapping_job.apply(kwargs=kwargs).get()
            job.refresh_from_db()
            self.stdout.write(
                self.style.SUCCESS(
                    f"Done. job={job.id} status={job.status} stats={job.stats}"
                )
            )
        else:
            async_result = run_mapping_job.delay(**kwargs)
            self.stdout.write(
                self.style.SUCCESS(
                    f"Enqueued task={async_result.id} for job={job.id}"
                )
            )
