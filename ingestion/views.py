from __future__ import annotations

from dataclasses import asdict

from drf_spectacular.utils import OpenApiParameter, extend_schema
from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from ingestion.filters import DocumentFilter
from ingestion.models import IngestionJob
from ingestion.serializers import (
    IngestionJobListSerializer,
    IngestionJobSerializer,
    RunIngestionResponseSerializer,
    SearchRequestSerializer,
    SearchResponseSerializer,
)
from ingestion.services import SearchRequest, run_search
from ingestion.tasks import run_ingestion_job
from projects.scoping import get_owned_project, require_owned_project

DEFAULT_JOB_LIMIT = 50
MAX_JOB_LIMIT = 500

JOB_NOT_FOUND = {"detail": "job not found"}


def _owned_jobs(request: Request):
    """IngestionJobs whose project belongs to the requesting user."""
    return IngestionJob.objects.filter(project__owner=request.user)


def _serialize_job(job: IngestionJob) -> dict:
    return {
        "id": job.id,
        "status": job.status,
        "query": job.query,
        "sources": job.sources or [],
        "limit": job.limit,
        "params": job.params or {},
        "stats": job.stats or {},
        "result_count": job.result_count,
        "error": job.error or "",
        "created_at": job.created_at,
        "finished_at": job.finished_at,
    }


@extend_schema(
    tags=["Ingestion"],
)
class SearchView(APIView):
    @extend_schema(
        request=SearchRequestSerializer,
        responses=SearchResponseSerializer,
        operation_id="ingestion_search",
        description=(
            "Run a query against the configured corpus sources (OpenAlex, "
            "arXiv), normalize, filter, deduplicate and optionally persist."
        ),
    )
    def post(self, request: Request) -> Response:
        serializer = SearchRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        project = get_owned_project(request, data["project_id"])

        doc_filter = DocumentFilter(
            year_min=data.get("year_min"),
            year_max=data.get("year_max"),
            require_abstract=data.get("require_abstract", False),
        )
        req = SearchRequest(
            query=data["query"],
            project=project,
            sources=list(data.get("sources") or []),
            limit=data["limit"],
            dedupe=data["dedupe"],
            persist=data["persist"],
            doc_filter=doc_filter,
        )
        result = run_search(req)

        payload = {
            "documents": [asdict(d) for d in result.documents],
            "per_source_counts": result.per_source_counts,
            "filtered_out": result.filtered_out,
            "duplicates_collapsed": result.duplicates_collapsed,
            "persisted": result.persisted,
        }
        response = SearchResponseSerializer(payload)
        return Response(response.data, status=status.HTTP_200_OK)


@extend_schema(tags=["Ingestion"])
class RunIngestionView(APIView):
    @extend_schema(
        request=SearchRequestSerializer,
        responses={202: RunIngestionResponseSerializer},
        operation_id="ingestion_run",
        description=(
            "Create an IngestionJob and enqueue the corpus search asynchronously. "
            "Returns 202 with the job_id; clients should poll "
            "/api/ingest/jobs/{id}/ for progress. Documents are always persisted "
            "into the project's corpus (use /api/ingest/search/ for a synchronous "
            "preview)."
        ),
    )
    def post(self, request: Request) -> Response:
        serializer = SearchRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        project = get_owned_project(request, data["project_id"])

        job = IngestionJob.objects.create(
            project=project,
            query=data["query"],
            sources=list(data.get("sources") or []),
            limit=data["limit"],
            params={
                "dedupe": data["dedupe"],
                "year_min": data.get("year_min"),
                "year_max": data.get("year_max"),
                "require_abstract": data.get("require_abstract", False),
            },
            status=IngestionJob.Status.PENDING,
        )
        async_result = run_ingestion_job.delay(job.id)
        payload = {
            "job_id": job.id,
            "status": job.status,
            "task_id": getattr(async_result, "id", None),
        }
        return Response(
            RunIngestionResponseSerializer(payload).data,
            status=status.HTTP_202_ACCEPTED,
        )


@extend_schema(tags=["Ingestion"])
class IngestionJobsView(APIView):
    @extend_schema(
        operation_id="ingestion_jobs_list",
        description="List ingestion jobs for a project (most recent first).",
        parameters=[
            OpenApiParameter(name="project_id", required=True, type=int),
            OpenApiParameter(name="limit", required=False, type=int),
            OpenApiParameter(
                name="status",
                required=False,
                type=str,
                enum=[c.value for c in IngestionJob.Status],
            ),
        ],
        responses=IngestionJobListSerializer,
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

        qs = (
            _owned_jobs(request)
            .filter(project=project)
            .order_by("-created_at", "-id")
        )
        status_filter = request.query_params.get("status")
        if status_filter is not None:
            if status_filter not in {c.value for c in IngestionJob.Status}:
                return Response(
                    {"detail": f"invalid status {status_filter!r}"},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            qs = qs.filter(status=status_filter)

        jobs = [_serialize_job(j) for j in qs[:limit]]
        payload = {"total": qs.count(), "jobs": jobs}
        return Response(
            IngestionJobListSerializer(payload).data, status=status.HTTP_200_OK
        )


@extend_schema(tags=["Ingestion"])
class IngestionJobDetailView(APIView):
    @extend_schema(
        operation_id="ingestion_job_detail",
        description="Retrieve a single ingestion job with full stats and error.",
        responses={200: IngestionJobSerializer, 404: None},
    )
    def get(self, request: Request, job_id: int) -> Response:
        try:
            job = _owned_jobs(request).get(pk=job_id)
        except IngestionJob.DoesNotExist:
            return Response(JOB_NOT_FOUND, status=status.HTTP_404_NOT_FOUND)
        return Response(
            IngestionJobSerializer(_serialize_job(job)).data,
            status=status.HTTP_200_OK,
        )
