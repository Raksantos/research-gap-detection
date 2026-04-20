from django.db import models


class Document(models.Model):
    source = models.CharField(max_length=32)
    external_id = models.CharField(max_length=255)
    title = models.TextField()
    abstract = models.TextField(blank=True, default="")
    authors = models.JSONField(default=list, blank=True)
    year = models.IntegerField(null=True, blank=True)
    doi = models.CharField(max_length=255, null=True, blank=True, db_index=True)
    keywords = models.JSONField(default=list, blank=True)
    url = models.URLField(max_length=1000, null=True, blank=True)
    sources = models.JSONField(default=list, blank=True)
    raw = models.JSONField(null=True, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["source", "external_id"],
                name="uniq_source_external_id",
            ),
        ]
        indexes = [
            models.Index(fields=["year"]),
            models.Index(fields=["source"]),
        ]

    def __str__(self) -> str:
        return f"[{self.source}] {self.title[:80]}"


class IngestionJob(models.Model):
    class Status(models.TextChoices):
        PENDING = "pending"
        RUNNING = "running"
        SUCCESS = "success"
        FAILED = "failed"

    query = models.TextField()
    sources = models.JSONField(default=list)
    limit = models.IntegerField(default=50)
    status = models.CharField(
        max_length=16, choices=Status.choices, default=Status.PENDING
    )
    result_count = models.IntegerField(default=0)
    error = models.TextField(blank=True, default="")

    created_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    def __str__(self) -> str:
        return f"Job({self.id}, {self.status}, {self.query[:40]!r})"
