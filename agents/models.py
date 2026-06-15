import uuid

from django.conf import settings
from django.db import models
from pgvector.django import VectorField

# sentence-transformers/all-MiniLM-L6-v2 (shared with the mapping embedder).
EMBEDDING_DIM = 384


class AgentRun(models.Model):
    """A single invocation of a multi-agent graph (gap_detection, feasibility, end_to_end).

    Sprint 1 only persists state; LangGraph wiring and the checkpoint resume
    flow land in Sprint 3, so `checkpoint_id`/`current_node` start empty.
    """

    class Graph(models.TextChoices):
        GAP_DETECTION = "gap_detection"
        FEASIBILITY = "feasibility"
        END_TO_END = "end_to_end"

    class Status(models.TextChoices):
        PENDING = "pending"
        RUNNING = "running"
        AWAITING_HUMAN_REVIEW = "awaiting_human_review"
        SUCCESS = "success"
        FAILED = "failed"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    graph = models.CharField(max_length=64, choices=Graph.choices)
    status = models.CharField(
        max_length=32, choices=Status.choices, default=Status.PENDING
    )
    checkpoint_id = models.CharField(max_length=128, blank=True, default="")
    current_node = models.CharField(max_length=64, blank=True, default="")
    config = models.JSONField(default=dict, blank=True)
    stats = models.JSONField(default=dict, blank=True)
    error = models.TextField(blank=True, default="")

    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="agent_runs",
    )
    project = models.ForeignKey(
        "projects.Project",
        on_delete=models.CASCADE,
        related_name="agent_runs",
    )
    # Bridge to the legacy job rows the graphs still produce as output
    # (GapDetectionJob / FeasibilityAssessment). Untyped on purpose — the
    # `graph` field tells you which table to look in.
    related_job_id = models.IntegerField(null=True, blank=True)
    # Sub-job ids the graph created, published mid-run (before the stage
    # finishes) so the UI can poll each stage's live progress.
    mapping_job_id = models.IntegerField(null=True, blank=True)
    gap_detection_job_id = models.IntegerField(null=True, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        indexes = [
            models.Index(fields=["project", "-created_at"]),
            models.Index(fields=["status", "-created_at"]),
        ]

    def __str__(self) -> str:
        return f"AgentRun({self.id}, {self.graph}, {self.status})"


class AgentHumanReview(models.Model):
    """A HITL pause point: the graph stops, persists `payload_in`, and resumes
    after the user POSTs a decision into `payload_out`."""

    class Node(models.TextChoices):
        GAP_APPROVAL = "gap_approval"
        WRITER_DRAFT = "writer_draft"

    run = models.ForeignKey(AgentRun, on_delete=models.CASCADE, related_name="reviews")
    node = models.CharField(max_length=64, choices=Node.choices)
    payload_in = models.JSONField(default=dict, blank=True)
    payload_out = models.JSONField(null=True, blank=True)
    decided_at = models.DateTimeField(null=True, blank=True)
    decided_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="agent_reviews",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [models.Index(fields=["run", "-created_at"])]

    def __str__(self) -> str:
        decided = "decided" if self.decided_at else "pending"
        return f"AgentHumanReview({self.id}, {self.node}, {decided})"


class AgentMemory(models.Model):
    """Per-scope semantic memory for few-shot recall (e.g. prior Writer drafts).

    Stored in Postgres via pgvector. Memory is scoped per agent role and
    optionally per project so isolated research efforts don't cross-pollinate.
    """

    class Scope(models.TextChoices):
        WRITER = "writer"
        REVIEWER = "reviewer"
        RESEARCHER = "researcher"
        PRIORITIZER = "prioritizer"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    scope = models.CharField(max_length=64, choices=Scope.choices)
    project = models.ForeignKey(
        "projects.Project",
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="agent_memories",
    )
    content = models.TextField()
    embedding = VectorField(dimensions=EMBEDDING_DIM)
    metadata = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [models.Index(fields=["scope", "project"])]

    def __str__(self) -> str:
        return f"AgentMemory({self.id}, {self.scope})"
