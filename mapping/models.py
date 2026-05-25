from django.db import models

from ingestion.models import Document


class MappingJob(models.Model):
    class Status(models.TextChoices):
        PENDING = "pending"
        RUNNING = "running"
        SUCCESS = "success"
        FAILED = "failed"

    project = models.ForeignKey(
        "projects.Project",
        on_delete=models.CASCADE,
        related_name="mapping_jobs",
    )
    status = models.CharField(
        max_length=16, choices=Status.choices, default=Status.PENDING
    )
    document_filter = models.JSONField(default=dict, blank=True)
    stats = models.JSONField(default=dict, blank=True)
    error = models.TextField(blank=True, default="")

    created_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    def __str__(self) -> str:
        return f"MappingJob({self.id}, {self.status})"


class DocumentEmbedding(models.Model):
    document = models.OneToOneField(
        Document, on_delete=models.CASCADE, related_name="embedding"
    )
    model_name = models.CharField(max_length=128)
    dim = models.IntegerField()
    vector = models.JSONField()

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [models.Index(fields=["model_name"])]

    def __str__(self) -> str:
        return f"Embedding(doc={self.document_id}, model={self.model_name})"


class Cluster(models.Model):
    job = models.ForeignKey(
        MappingJob, on_delete=models.CASCADE, related_name="clusters"
    )
    label = models.CharField(max_length=255, blank=True, default="")
    keywords = models.JSONField(default=list, blank=True)
    size = models.IntegerField(default=0)
    documents = models.ManyToManyField(
        Document, through="DocumentCluster", related_name="clusters"
    )

    class Meta:
        indexes = [models.Index(fields=["job"])]

    def __str__(self) -> str:
        return f"Cluster({self.id}, {self.label!r}, size={self.size})"


class DocumentCluster(models.Model):
    document = models.ForeignKey(Document, on_delete=models.CASCADE)
    cluster = models.ForeignKey(Cluster, on_delete=models.CASCADE)
    score = models.FloatField(default=0.0)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["document", "cluster"],
                name="uniq_document_cluster",
            ),
        ]


class Entity(models.Model):
    class Type(models.TextChoices):
        METHOD = "method"
        DATASET = "dataset"
        TASK = "task"
        METRIC = "metric"

    type = models.CharField(max_length=16, choices=Type.choices)
    name = models.CharField(max_length=255)
    normalized_name = models.CharField(max_length=255)

    documents = models.ManyToManyField(
        Document, through="DocumentEntity", related_name="entities"
    )

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["type", "normalized_name"],
                name="uniq_entity_type_name",
            ),
        ]
        indexes = [models.Index(fields=["type"])]

    def __str__(self) -> str:
        return f"{self.type}:{self.normalized_name}"


class DocumentEntity(models.Model):
    document = models.ForeignKey(Document, on_delete=models.CASCADE)
    entity = models.ForeignKey(Entity, on_delete=models.CASCADE)
    confidence = models.FloatField(default=1.0)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["document", "entity"],
                name="uniq_document_entity",
            ),
        ]


class CoOccurrence(models.Model):
    job = models.ForeignKey(
        MappingJob, on_delete=models.CASCADE, related_name="cooccurrences"
    )
    entity_a = models.ForeignKey(
        Entity, on_delete=models.CASCADE, related_name="cooc_as_a"
    )
    entity_b = models.ForeignKey(
        Entity, on_delete=models.CASCADE, related_name="cooc_as_b"
    )
    weight = models.IntegerField(default=1)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["job", "entity_a", "entity_b"],
                name="uniq_cooccurrence_pair",
            ),
            models.CheckConstraint(
                condition=models.Q(entity_a_id__lt=models.F("entity_b_id")),
                name="cooccurrence_ordered_pair",
            ),
        ]
        indexes = [models.Index(fields=["job", "weight"])]
