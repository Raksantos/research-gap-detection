from __future__ import annotations

from drf_spectacular.utils import OpenApiParameter, extend_schema
from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from gaps.models import Gap, GapDetectionJob
from gaps.serializers import (
    GapDetailSerializer,
    GapDetectionJobListSerializer,
    GapDetectionJobSerializer,
    GapReportSerializer,
    GapsResponseSerializer,
    RunGapDetectionRequestSerializer,
    RunGapDetectionResponseSerializer,
)
from gaps.services.report import build_report
from gaps.tasks import run_gap_detection_job
from mapping.models import MappingJob
from projects.scoping import require_owned_project


DEFAULT_JOB_LIMIT = 50
MAX_JOB_LIMIT = 500
DEFAULT_GAPS_LIMIT = 50
MAX_GAPS_LIMIT = 500

JOB_NOT_FOUND = {"detail": "job not found"}
GAP_NOT_FOUND = {"detail": "gap not found"}
MAPPING_JOB_NOT_FOUND = {"detail": "mapping job not found"}


def _owned_jobs(request: Request):
    """GapDetectionJobs whose project belongs to the requesting user."""
    return GapDetectionJob.objects.filter(project__owner=request.user)


def _serialize_job(job: GapDetectionJob) -> dict:
    return {
        "id": job.id,
        "status": job.status,
        "mapping_job_id": job.mapping_job_id,
        "llm_model": job.llm_model or "",
        "llm_base_url": job.llm_base_url or "",
        "config": job.config or {},
        "stats": job.stats or {},
        "error": job.error or "",
        "created_at": job.created_at,
        "finished_at": job.finished_at,
    }


def _entity_ref(entity) -> dict | None:
    if entity is None:
        return None
    return {"id": entity.id, "type": entity.type, "name": entity.name}


def _serialize_gap_list_item(gap: Gap) -> dict:
    return {
        "id": gap.id,
        "type": gap.type,
        "entity_a": _entity_ref(gap.entity_a),
        "entity_b": _entity_ref(gap.entity_b),
        "rarity_score": gap.rarity_score,
        "support_count": gap.support_count,
        "summary": gap.summary or "",
    }


def _serialize_gap_detail(gap: Gap) -> dict:
    evidence = [
        {
            "document_id": e.document_id,
            "title": e.document.title or "",
            "doi": e.document.doi,
            "url": e.document.url,
            "phrase_type": e.phrase_type,
            "quote": e.quote or "",
            "llm_confidence": e.llm_confidence,
        }
        for e in gap.evidence.select_related("document").all()
    ]
    return {
        "id": gap.id,
        "job_id": gap.job_id,
        "type": gap.type,
        "entity_a": _entity_ref(gap.entity_a),
        "entity_b": _entity_ref(gap.entity_b),
        "rarity_score": gap.rarity_score,
        "support_count": gap.support_count,
        "summary": gap.summary or "",
        "rationale": gap.rationale or "",
        "evidence": evidence,
    }


@extend_schema(tags=["Gaps"])
class RunGapDetectionView(APIView):
    @extend_schema(
        operation_id="gaps_run",
        description=(
            "Create a new GapDetectionJob bound to an existing successful "
            "MappingJob and enqueue the detection pipeline. Returns 202 with "
            "the job_id; clients should poll /api/gaps/jobs/{id}/."
        ),
        request=RunGapDetectionRequestSerializer,
        responses={202: RunGapDetectionResponseSerializer},
    )
    def post(self, request: Request) -> Response:
        serializer = RunGapDetectionRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        try:
            mapping_job = MappingJob.objects.filter(project__owner=request.user).get(
                pk=data["mapping_job_id"]
            )
        except MappingJob.DoesNotExist:
            return Response(MAPPING_JOB_NOT_FOUND, status=status.HTTP_404_NOT_FOUND)

        if mapping_job.status != MappingJob.Status.SUCCESS:
            return Response(
                {
                    "detail": (
                        f"mapping job {mapping_job.id} is in status "
                        f"{mapping_job.status!r}; must be 'success' to run "
                        "gap detection"
                    )
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        config = {}
        if "rarity_threshold" in data:
            config["rarity_threshold"] = data["rarity_threshold"]
        if "max_gaps" in data:
            config["max_gaps"] = data["max_gaps"]
        if "llm_model" in data:
            config["llm_model"] = data["llm_model"]

        job = GapDetectionJob.objects.create(
            project=mapping_job.project,
            mapping_job=mapping_job,
            status=GapDetectionJob.Status.PENDING,
            config=config,
        )

        task_kwargs: dict = {"job_id": job.id}
        if "llm_model" in data:
            task_kwargs["llm_model"] = data["llm_model"]
        if "rarity_threshold" in data:
            task_kwargs["rarity_threshold"] = data["rarity_threshold"]
        if "max_gaps" in data:
            task_kwargs["max_gaps"] = data["max_gaps"]

        async_result = run_gap_detection_job.delay(**task_kwargs)
        payload = {
            "job_id": job.id,
            "status": job.status,
            "task_id": getattr(async_result, "id", None),
        }
        return Response(
            RunGapDetectionResponseSerializer(payload).data,
            status=status.HTTP_202_ACCEPTED,
        )


@extend_schema(tags=["Gaps"])
class GapDetectionJobsView(APIView):
    @extend_schema(
        operation_id="gaps_jobs_list",
        description="List gap-detection jobs for a project (most recent first).",
        parameters=[
            OpenApiParameter(name="project_id", required=True, type=int),
            OpenApiParameter(name="limit", required=False, type=int),
            OpenApiParameter(name="mapping_job_id", required=False, type=int),
            OpenApiParameter(
                name="status",
                required=False,
                type=str,
                enum=[c.value for c in GapDetectionJob.Status],
            ),
        ],
        responses=GapDetectionJobListSerializer,
    )
    def get(self, request: Request) -> Response:
        project = require_owned_project(request)

        try:
            limit = int(request.query_params.get("limit", DEFAULT_JOB_LIMIT))
        except ValueError:
            return Response(
                {"detail": "limit must be an integer"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        limit = max(1, min(limit, MAX_JOB_LIMIT))

        qs = _owned_jobs(request).filter(project=project).order_by("-created_at", "-id")

        status_filter = request.query_params.get("status")
        if status_filter is not None:
            if status_filter not in {c.value for c in GapDetectionJob.Status}:
                return Response(
                    {"detail": f"invalid status {status_filter!r}"},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            qs = qs.filter(status=status_filter)

        mapping_job_id = request.query_params.get("mapping_job_id")
        if mapping_job_id is not None:
            try:
                qs = qs.filter(mapping_job_id=int(mapping_job_id))
            except ValueError:
                return Response(
                    {"detail": "mapping_job_id must be an integer"},
                    status=status.HTTP_400_BAD_REQUEST,
                )

        jobs = [_serialize_job(j) for j in qs[:limit]]
        payload = {"total": qs.count(), "jobs": jobs}
        return Response(
            GapDetectionJobListSerializer(payload).data,
            status=status.HTTP_200_OK,
        )


@extend_schema(tags=["Gaps"])
class GapDetectionJobDetailView(APIView):
    @extend_schema(
        operation_id="gaps_job_detail",
        description="Retrieve a single gap-detection job with full stats and error.",
        responses={200: GapDetectionJobSerializer, 404: None},
    )
    def get(self, request: Request, job_id: int) -> Response:
        try:
            job = _owned_jobs(request).get(pk=job_id)
        except GapDetectionJob.DoesNotExist:
            return Response(JOB_NOT_FOUND, status=status.HTTP_404_NOT_FOUND)
        return Response(
            GapDetectionJobSerializer(_serialize_job(job)).data,
            status=status.HTTP_200_OK,
        )


@extend_schema(tags=["Gaps"])
class GapDetectionJobGapsView(APIView):
    @extend_schema(
        operation_id="gaps_job_gaps",
        description=(
            "List the gaps produced by a job, ordered by descending rarity "
            "score, optionally filtered by gap type."
        ),
        parameters=[
            OpenApiParameter(name="limit", required=False, type=int),
            OpenApiParameter(
                name="type",
                required=False,
                type=str,
                enum=[c.value for c in Gap.Type],
            ),
        ],
        responses={200: GapsResponseSerializer, 404: None},
    )
    def get(self, request: Request, job_id: int) -> Response:
        try:
            job = _owned_jobs(request).get(pk=job_id)
        except GapDetectionJob.DoesNotExist:
            return Response(JOB_NOT_FOUND, status=status.HTTP_404_NOT_FOUND)

        try:
            limit = int(request.query_params.get("limit", DEFAULT_GAPS_LIMIT))
        except ValueError:
            return Response(
                {"detail": "limit must be an integer"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        limit = max(1, min(limit, MAX_GAPS_LIMIT))

        qs = (
            Gap.objects.filter(job=job)
            .select_related("entity_a", "entity_b")
            .order_by("-rarity_score", "id")
        )
        type_filter = request.query_params.get("type")
        if type_filter is not None:
            if type_filter not in {c.value for c in Gap.Type}:
                return Response(
                    {"detail": f"invalid gap type {type_filter!r}"},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            qs = qs.filter(type=type_filter)

        gaps = [_serialize_gap_list_item(g) for g in qs[:limit]]
        payload = {"job_id": job.id, "total": qs.count(), "gaps": gaps}
        return Response(GapsResponseSerializer(payload).data, status=status.HTTP_200_OK)


@extend_schema(tags=["Gaps"])
class GapDetectionJobReportView(APIView):
    @extend_schema(
        operation_id="gaps_job_report",
        description=(
            "Auditable, evidence-grounded report for a job: candidate "
            "opportunities ranked by priority, each joined to its feasibility "
            "assessment, confidence label, and the corpus evidence behind it "
            "(the paper's final 'Explanation' pipeline stage)."
        ),
        parameters=[OpenApiParameter(name="top_n", required=False, type=int)],
        responses={200: GapReportSerializer, 404: None},
    )
    def get(self, request: Request, job_id: int) -> Response:
        try:
            job = _owned_jobs(request).get(pk=job_id)
        except GapDetectionJob.DoesNotExist:
            return Response(JOB_NOT_FOUND, status=status.HTTP_404_NOT_FOUND)

        top_n = request.query_params.get("top_n")
        if top_n is not None:
            try:
                top_n = max(1, int(top_n))
            except ValueError:
                return Response(
                    {"detail": "top_n must be an integer"},
                    status=status.HTTP_400_BAD_REQUEST,
                )

        report = build_report(job, top_n=top_n)
        return Response(GapReportSerializer(report).data, status=status.HTTP_200_OK)


@extend_schema(tags=["Gaps"])
class GapDetailView(APIView):
    @extend_schema(
        operation_id="gaps_gap_detail",
        description="Retrieve a single gap with all evidence rows.",
        responses={200: GapDetailSerializer, 404: None},
    )
    def get(self, request: Request, gap_id: int) -> Response:
        try:
            gap = (
                Gap.objects.filter(job__project__owner=request.user)
                .select_related("entity_a", "entity_b", "job")
                .get(pk=gap_id)
            )
        except Gap.DoesNotExist:
            return Response(GAP_NOT_FOUND, status=status.HTTP_404_NOT_FOUND)
        return Response(
            GapDetailSerializer(_serialize_gap_detail(gap)).data,
            status=status.HTTP_200_OK,
        )
