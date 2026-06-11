from django.conf import settings
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models

from gaps.models import Gap, GapDetectionJob


class ExpertLabel(models.Model):
    """A domain expert's judgement of a single candidate gap.

    This is the ground truth the evaluation harness measures the system against
    (paper Section VIII.C: "the identified gaps should be validated with at least
    one domain expert") and the persisted form of the "expert feedback" state
    listed in Section III.A. Several experts may label the same gap; the service
    aggregates across evaluators.
    """

    gap = models.ForeignKey(
        Gap, on_delete=models.CASCADE, related_name="expert_labels"
    )
    evaluator = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="expert_labels",
    )
    # Graded relevance (1 = irrelevant, 5 = highly relevant). Drives the
    # rank-correlation metrics and the graded nDCG gain.
    relevance = models.PositiveSmallIntegerField(
        validators=[MinValueValidator(1), MaxValueValidator(5)]
    )
    is_plausible = models.BooleanField(default=False)
    is_novel = models.BooleanField(default=False)
    # A gap the expert considers a trivial/known absence rather than a real
    # opportunity (paper Section VIII.C names trivial gaps as the central risk).
    is_trivial = models.BooleanField(default=False)
    notes = models.TextField(blank=True, default="")

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["gap", "evaluator"], name="uniq_expert_label_per_evaluator"
            )
        ]
        indexes = [models.Index(fields=["gap"])]

    def __str__(self) -> str:
        return f"ExpertLabel(gap={self.gap_id}, relevance={self.relevance})"


class EvaluationRun(models.Model):
    """A computed comparison of ranking strategies for one gap-detection job.

    Persists the metrics table produced by ``evaluation.services.evaluate_job``:
    label-free divergence of each baseline from the full system, plus (when
    expert labels exist) rank correlation and precision/recall against the
    expert ground truth (paper Section VIII.B/C).
    """

    job = models.ForeignKey(
        GapDetectionJob,
        on_delete=models.CASCADE,
        related_name="evaluation_runs",
    )
    config = models.JSONField(default=dict, blank=True)
    metrics = models.JSONField(default=dict, blank=True)
    total_gaps = models.IntegerField(default=0)
    labeled_gaps = models.IntegerField(default=0)

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [models.Index(fields=["job", "-created_at"])]

    def __str__(self) -> str:
        return f"EvaluationRun(job={self.job_id}, labeled={self.labeled_gaps})"
