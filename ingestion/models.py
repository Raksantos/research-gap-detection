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
    # Citation count from the source (paper Section III.B); null when no source
    # reported one. Feeds the citation-based relevance signal in prioritization.
    citation_count = models.IntegerField(null=True, blank=True)
    sources = models.JSONField(default=list, blank=True)
    raw = models.JSONField(null=True, blank=True)

    # Corpus membership: a Document stays global and deduplicated, but is
    # associated to one or more projects through ProjectDocument. The corpus of
    # project X is Document.objects.filter(projects=X).
    projects = models.ManyToManyField(
        "projects.Project",
        through="ProjectDocument",
        related_name="documents",
        blank=True,
    )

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

    project = models.ForeignKey(
        "projects.Project",
        on_delete=models.CASCADE,
        related_name="ingestion_jobs",
        null=True,
        blank=True,
    )
    query = models.TextField()
    sources = models.JSONField(default=list)
    limit = models.IntegerField(default=50)
    # Request knobs beyond the columns above: dedupe, year_min, year_max,
    # require_abstract.
    params = models.JSONField(default=dict, blank=True)
    status = models.CharField(
        max_length=16, choices=Status.choices, default=Status.PENDING
    )
    # per_source_counts, filtered_out, duplicates_collapsed, persisted.
    stats = models.JSONField(default=dict, blank=True)
    result_count = models.IntegerField(default=0)
    error = models.TextField(blank=True, default="")

    created_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    def __str__(self) -> str:
        return f"Job({self.id}, {self.status}, {self.query[:40]!r})"


class ProjectDocument(models.Model):
    """Through-model linking a Document into a project's corpus."""

    project = models.ForeignKey(
        "projects.Project",
        on_delete=models.CASCADE,
        related_name="document_links",
    )
    document = models.ForeignKey(
        Document, on_delete=models.CASCADE, related_name="project_links"
    )
    added_at = models.DateTimeField(auto_now_add=True)
    # Which ingestion run pulled the document in. Nullable: search currently
    # persists synchronously without an IngestionJob, and a document may be
    # added to a project by other means later.
    added_via_job = models.ForeignKey(
        IngestionJob,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="added_documents",
    )

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["project", "document"],
                name="uniq_project_document",
            ),
        ]
        indexes = [models.Index(fields=["project"])]

    def __str__(self) -> str:
        return f"ProjectDocument(project={self.project_id}, doc={self.document_id})"
