from __future__ import annotations

import hashlib
from collections.abc import Sequence
from io import StringIO

from django.core.management import call_command
from django.test import TestCase

from ingestion.models import Document
from mapping.models import DocumentEmbedding
from mapping.services.embed import document_text, embed_documents


class FakeEmbedder:
    """Deterministic embedder — maps each text to a small vector."""

    def __init__(self, model_name: str = "fake-model", dim: int = 4) -> None:
        self.model_name = model_name
        self.dim = dim
        self.calls: list[list[str]] = []

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        out: list[list[float]] = []
        for text in texts:
            h = hashlib.sha256(text.encode()).digest()
            out.append([b / 255.0 for b in h[: self.dim]])
        return out


class DocumentTextTests(TestCase):
    def test_joins_title_and_abstract(self):
        doc = Document(title="Title", abstract="Body")
        self.assertEqual(document_text(doc), "Title\n\nBody")

    def test_skips_empty_abstract(self):
        doc = Document(title="Only title", abstract="")
        self.assertEqual(document_text(doc), "Only title")


class EmbedDocumentsTests(TestCase):
    def setUp(self):
        self.docs = [
            Document.objects.create(
                source="openalex",
                external_id=f"W{i}",
                title=f"Paper {i}",
                abstract=f"Abstract {i}",
            )
            for i in range(5)
        ]

    def test_writes_embeddings_and_batches(self):
        embedder = FakeEmbedder(dim=4)
        written = embed_documents(self.docs, embedder, batch_size=2)

        self.assertEqual(written, 5)
        self.assertEqual(DocumentEmbedding.objects.count(), 5)
        # 5 docs at batch_size=2 → 3 batches (2, 2, 1)
        self.assertEqual([len(c) for c in embedder.calls], [2, 2, 1])

        emb = DocumentEmbedding.objects.get(document=self.docs[0])
        self.assertEqual(emb.model_name, "fake-model")
        self.assertEqual(emb.dim, 4)
        self.assertEqual(len(emb.vector), 4)

    def test_reembedding_updates_in_place(self):
        embed_documents(self.docs[:1], FakeEmbedder(model_name="m1"), batch_size=8)
        embed_documents(self.docs[:1], FakeEmbedder(model_name="m2"), batch_size=8)
        emb = DocumentEmbedding.objects.get(document=self.docs[0])
        self.assertEqual(emb.model_name, "m2")
        self.assertEqual(DocumentEmbedding.objects.count(), 1)


class EmbedCommandTests(TestCase):
    def setUp(self):
        Document.objects.create(source="arxiv", external_id="A1", title="A one")
        Document.objects.create(source="arxiv", external_id="A2", title="A two")
        Document.objects.create(source="openalex", external_id="W1", title="W one")

    def test_source_filter(self):
        from mapping.management.commands import embed_documents as cmd_module

        cmd_module.SentenceTransformerEmbedder = lambda model_name: FakeEmbedder(
            model_name=model_name
        )
        try:
            out = StringIO()
            call_command(
                "embed_documents", "--source", "arxiv", "--model", "m", stdout=out
            )
            self.assertEqual(DocumentEmbedding.objects.count(), 2)
            self.assertTrue(
                all(
                    e.document.source == "arxiv"
                    for e in DocumentEmbedding.objects.all()
                )
            )
        finally:
            from mapping.services.embed import SentenceTransformerEmbedder

            cmd_module.SentenceTransformerEmbedder = SentenceTransformerEmbedder

    def test_only_missing_skips_embedded_docs(self):
        from mapping.management.commands import embed_documents as cmd_module

        cmd_module.SentenceTransformerEmbedder = lambda model_name: FakeEmbedder(
            model_name=model_name
        )
        try:
            call_command("embed_documents", "--model", "m", stdout=StringIO())
            self.assertEqual(DocumentEmbedding.objects.count(), 3)

            Document.objects.create(source="arxiv", external_id="A3", title="A three")
            call_command(
                "embed_documents",
                "--model",
                "m",
                "--only-missing",
                stdout=StringIO(),
            )
            self.assertEqual(DocumentEmbedding.objects.count(), 4)
        finally:
            from mapping.services.embed import SentenceTransformerEmbedder

            cmd_module.SentenceTransformerEmbedder = SentenceTransformerEmbedder
