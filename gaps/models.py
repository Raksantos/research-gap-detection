from django.db import models

from ingestion.models import Document
from mapping.models import Cluster, Entity, MappingJob


class GapDetectionJob(models.Model):
    class Status(models.TextChoices):
        PENDING = "pending"
        RUNNING = "running"
        SUCCESS = "success"
        FAILED = "failed"

    project = models.ForeignKey(
        "projects.Project",
        on_delete=models.CASCADE,
        related_name="gap_detection_jobs",
    )
    status = models.CharField(
        max_length=16, choices=Status.choices, default=Status.PENDING
    )
    mapping_job = models.ForeignKey(
        MappingJob, on_delete=models.CASCADE, related_name="gap_jobs"
    )
    llm_model = models.CharField(max_length=64, blank=True, default="")
    llm_base_url = models.CharField(max_length=255, blank=True, default="")
    config = models.JSONField(default=dict, blank=True)
    stats = models.JSONField(default=dict, blank=True)
    error = models.TextField(blank=True, default="")

    created_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        indexes = [models.Index(fields=["status", "-created_at"])]

    def __str__(self) -> str:
        return f"GapDetectionJob({self.id}, {self.status})"


class Gap(models.Model):
    class Type(models.TextChoices):
        RARE_COMBINATION = "rare_combination"
        LIMITATION = "limitation"
        FUTURE_WORK = "future_work"
        UNDEREXPLORED_TOPIC = "underexplored_topic"

    job = models.ForeignKey(
        GapDetectionJob, on_delete=models.CASCADE, related_name="gaps"
    )
    type = models.CharField(max_length=24, choices=Type.choices)
    entity_a = models.ForeignKey(
        Entity,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="gaps_as_a",
    )
    entity_b = models.ForeignKey(
        Entity,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="gaps_as_b",
    )
    topic = models.ForeignKey(
        Cluster,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="gaps",
    )
    rarity_score = models.FloatField(default=0.0)
    support_count = models.IntegerField(default=0)
    # Mean citation count over the gap's support documents that report one
    # (0.0 when none do). A research-relevance signal for prioritization
    # (paper Section IV.B.4); kept raw and auditable, normalised at ranking time.
    mean_citations = models.FloatField(default=0.0)
    summary = models.TextField(blank=True, default="")
    rationale = models.TextField(blank=True, default="")
    priority_rank = models.PositiveIntegerField(null=True, blank=True)

    class Meta:
        indexes = [
            models.Index(fields=["job", "-rarity_score"]),
            models.Index(fields=["type"]),
            models.Index(fields=["job", "priority_rank"]),
        ]

    def __str__(self) -> str:
        return f"Gap({self.id}, {self.type}, score={self.rarity_score:.2f})"


class GapEvidence(models.Model):
    class PhraseType(models.TextChoices):
        FUTURE_WORK = "future_work"
        LIMITATION = "limitation"
        UNDEREXPLORED = "underexplored"
        REMAINS_UNCLEAR = "remains_unclear"
        IMPLICIT_LLM = "implicit_llm"
        NONE = "none"

    gap = models.ForeignKey(Gap, on_delete=models.CASCADE, related_name="evidence")
    document = models.ForeignKey(Document, on_delete=models.CASCADE)
    phrase_type = models.CharField(
        max_length=24, choices=PhraseType.choices, default=PhraseType.NONE
    )
    quote = models.TextField(blank=True, default="")
    llm_confidence = models.FloatField(default=0.0)
    llm_raw = models.JSONField(default=dict, blank=True)

    class Meta:
        indexes = [models.Index(fields=["gap"])]


class LLMResponseCache(models.Model):
    key = models.CharField(max_length=64, unique=True)
    prompt_version = models.CharField(max_length=32)
    response = models.JSONField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [models.Index(fields=["prompt_version", "-created_at"])]

    def __str__(self) -> str:
        return f"LLMResponseCache({self.key[:12]}, {self.prompt_version})"
