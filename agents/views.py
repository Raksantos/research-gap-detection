from __future__ import annotations

from drf_spectacular.utils import extend_schema
from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from agents.models import AgentRun
from agents.serializers import (
    AgentRunCreatedSerializer,
    AgentRunCreateSerializer,
    AgentRunResumeSerializer,
    AgentRunSerializer,
)
from agents.runner import run_metrics
from agents.tasks import run_graph
from projects.models import Project

RUN_NOT_FOUND = {"detail": "agent run not found"}


_ACTIVE_STATUSES = {
    AgentRun.Status.PENDING,
    AgentRun.Status.RUNNING,
    AgentRun.Status.AWAITING_HUMAN_REVIEW,
}


def _mapping_stats(job_id: int | None) -> dict | None:
    if job_id is None:
        return None
    from mapping.models import MappingJob

    job = MappingJob.objects.filter(pk=job_id).only("status", "stats").first()
    return {"status": job.status, "stats": job.stats or {}} if job else None


def _gap_stats(job_id: int | None) -> dict | None:
    if job_id is None:
        return None
    from gaps.models import GapDetectionJob

    job = GapDetectionJob.objects.filter(pk=job_id).only("status", "stats").first()
    return {"status": job.status, "stats": job.stats or {}} if job else None


def _serialize_run(run: AgentRun) -> dict:
    pending = (
        run.reviews.filter(decided_at__isnull=True).order_by("-created_at").first()
    )
    # Sub-job stats only while the run is active (keeps history listing cheap;
    # terminal runs expose their per-stage summaries in `stats`).
    active = run.status in _ACTIVE_STATUSES
    return {
        "id": run.id,
        "graph": run.graph,
        "status": run.status,
        "current_node": run.current_node,
        "config": run.config or {},
        "stats": run.stats or {},
        "error": run.error or "",
        "related_job_id": run.related_job_id,
        "mapping_job_id": run.mapping_job_id,
        "gap_detection_job_id": run.gap_detection_job_id,
        "mapping_stats": _mapping_stats(run.mapping_job_id) if active else None,
        "gap_detection_stats": _gap_stats(run.gap_detection_job_id) if active else None,
        "pending_review": pending.payload_in if pending is not None else None,
        "metrics": run_metrics(run),
        "created_at": run.created_at,
        "updated_at": run.updated_at,
        "finished_at": run.finished_at,
    }


def _owned_runs(request: Request):
    return AgentRun.objects.filter(project__owner=request.user)


@extend_schema(tags=["Agents"])
class AgentRunListCreateView(APIView):
    @extend_schema(
        operation_id="agents_run_create",
        request=AgentRunCreateSerializer,
        responses={202: AgentRunCreatedSerializer, 404: None},
    )
    def post(self, request: Request) -> Response:
        serializer = AgentRunCreateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        try:
            project = Project.objects.get(pk=data["project_id"], owner=request.user)
        except Project.DoesNotExist:
            return Response(
                {"detail": "project not found"}, status=status.HTTP_404_NOT_FOUND
            )

        run = AgentRun.objects.create(
            graph=data["graph"],
            project=project,
            owner=request.user,
            config=data.get("config") or {},
        )
        run_graph.delay(str(run.id))
        return Response(
            {"run_id": str(run.id), "status": run.status},
            status=status.HTTP_202_ACCEPTED,
        )

    @extend_schema(
        operation_id="agents_run_list",
        responses=AgentRunSerializer(many=True),
    )
    def get(self, request: Request) -> Response:
        qs = _owned_runs(request).order_by("-created_at")
        project_id = request.query_params.get("project_id")
        if project_id is not None:
            try:
                qs = qs.filter(project_id=int(project_id))
            except ValueError:
                return Response(
                    {"detail": "project_id must be an integer"},
                    status=status.HTTP_400_BAD_REQUEST,
                )
        return Response(
            AgentRunSerializer([_serialize_run(r) for r in qs[:100]], many=True).data
        )


@extend_schema(tags=["Agents"])
class AgentRunDetailView(APIView):
    @extend_schema(
        operation_id="agents_run_detail",
        responses={200: AgentRunSerializer, 404: None},
    )
    def get(self, request: Request, run_id: str) -> Response:
        try:
            run = _owned_runs(request).get(pk=run_id)
        except AgentRun.DoesNotExist:
            return Response(RUN_NOT_FOUND, status=status.HTTP_404_NOT_FOUND)
        return Response(AgentRunSerializer(_serialize_run(run)).data)


@extend_schema(tags=["Agents"])
class AgentRunResumeView(APIView):
    @extend_schema(
        operation_id="agents_run_resume",
        request=AgentRunResumeSerializer,
        responses={202: AgentRunCreatedSerializer, 400: None, 404: None},
    )
    def post(self, request: Request, run_id: str) -> Response:
        try:
            run = _owned_runs(request).get(pk=run_id)
        except AgentRun.DoesNotExist:
            return Response(RUN_NOT_FOUND, status=status.HTTP_404_NOT_FOUND)

        if run.status != AgentRun.Status.AWAITING_HUMAN_REVIEW:
            return Response(
                {
                    "detail": (
                        f"run {run_id} is {run.status!r}; can only resume a run "
                        "awaiting human review"
                    )
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        serializer = AgentRunResumeSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        run_graph.delay(
            str(run.id),
            resume_decision=serializer.validated_data["decision"],
            decided_by_id=request.user.id,
        )
        return Response(
            {"run_id": str(run.id), "status": AgentRun.Status.RUNNING},
            status=status.HTTP_202_ACCEPTED,
        )
