from __future__ import annotations

from django.core.management.base import BaseCommand

from ingestion.models import Document
from mapping.services.embed import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MODEL,
    SentenceTransformerEmbedder,
    embed_documents,
)


class Command(BaseCommand):
    help = "Generate embeddings for ingested documents."

    def add_arguments(self, parser) -> None:
        parser.add_argument("--model", default=DEFAULT_MODEL)
        parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
        parser.add_argument("--limit", type=int, default=None)
        parser.add_argument("--source", default=None)
        parser.add_argument(
            "--only-missing",
            action="store_true",
            help="Skip documents that already have an embedding for this model.",
        )

    def handle(self, *args, **opts) -> None:
        qs = Document.objects.all()
        if opts["source"]:
            qs = qs.filter(source=opts["source"])
        if opts["only_missing"]:
            qs = qs.exclude(embedding__model_name=opts["model"])
        if opts["limit"]:
            qs = qs[: opts["limit"]]

        total = qs.count() if not opts["limit"] else min(qs.count(), opts["limit"])
        if total == 0:
            self.stdout.write("No documents to embed.")
            return

        self.stdout.write(f"Embedding {total} documents using {opts['model']}…")
        embedder = SentenceTransformerEmbedder(model_name=opts["model"])
        written = embed_documents(qs, embedder, opts["batch_size"])
        self.stdout.write(self.style.SUCCESS(f"Done. Wrote {written} embeddings."))
