from django.db import models

from gaps.models import Gap


class FeasibilityAssessment(models.Model):
    class Tier(models.TextChoices):
        LOW = "low"
        MED = "med"
        HIGH = "high"

    gap = models.OneToOneField(
        Gap, on_delete=models.CASCADE, related_name="feasibility_assessment"
    )

    dataset_score = models.FloatField(default=0.0)
    benchmark_score = models.FloatField(default=0.0)
    framework_score = models.FloatField(default=0.0)
    cost_score = models.FloatField(default=0.0)
    complexity_score = models.FloatField(default=0.0)
    maturity_score = models.FloatField(default=0.0)
    overall_score = models.FloatField(default=0.0)

    cost_tier = models.CharField(max_length=8, choices=Tier.choices)
    complexity_tier = models.CharField(max_length=8, choices=Tier.choices)
    maturity_tier = models.CharField(
        max_length=8, choices=Tier.choices, default=Tier.MED
    )

    matched_datasets = models.JSONField(default=list, blank=True)
    matched_benchmarks = models.JSONField(default=list, blank=True)
    matched_frameworks = models.JSONField(default=list, blank=True)

    justification = models.TextField(blank=True, default="")
    is_attackable = models.BooleanField(default=False)
    attackable_reasoning = models.TextField(blank=True, default="")
    area_constraints = models.JSONField(default=dict, blank=True)
    config = models.JSONField(default=dict, blank=True)
    llm_model = models.CharField(max_length=64)
    llm_raw = models.JSONField(default=dict, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [
            models.Index(fields=["gap"]),
            models.Index(fields=["-overall_score"]),
        ]

    def __str__(self) -> str:
        return (
            f"FeasibilityAssessment(gap={self.gap_id}, score={self.overall_score:.2f})"
        )


class ExternalLookupCache(models.Model):
    provider = models.CharField(max_length=32)
    query = models.TextField()
    key = models.CharField(max_length=64, unique=True)
    response = models.JSONField()
    status_code = models.IntegerField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [
            models.Index(fields=["provider", "created_at"]),
        ]

    def __str__(self) -> str:
        return f"ExternalLookupCache({self.provider}, {self.key[:12]})"
