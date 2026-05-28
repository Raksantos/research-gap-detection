from __future__ import annotations

from django.core.management.base import BaseCommand

from ingestion.models import Document
from mapping.services.extract import extract_entities


class Command(BaseCommand):
    help = (
        "Extract methods/datasets/tasks/metrics from documents via rule-based matching."
    )

    def add_arguments(self, parser) -> None:
        parser.add_argument("--source", default=None)
        parser.add_argument("--limit", type=int, default=None)

    def handle(self, *args, **opts) -> None:
        qs = Document.objects.all()
        if opts["source"]:
            qs = qs.filter(source=opts["source"])
        if opts["limit"]:
            qs = qs[: opts["limit"]]

        total = qs.count() if not opts["limit"] else min(qs.count(), opts["limit"])
        if total == 0:
            self.stdout.write("No documents to process.")
            return

        self.stdout.write(f"Extracting entities from {total} documents…")
        stats = extract_entities(qs)
        self.stdout.write(
            self.style.SUCCESS(
                f"Done. new_entities={stats['new_entities']} "
                f"new_links={stats['new_links']}"
            )
        )
