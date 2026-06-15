from __future__ import annotations

from django.db.models import Count, F, Q

from drf_spectacular.utils import OpenApiParameter, extend_schema
from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from mapping.models import Cluster, CoOccurrence, Entity, MappingJob
from projects.scoping import get_owned_project, require_owned_project
from mapping.serializers import (
    CoOccurrencesResponseSerializer,
    EntitiesResponseSerializer,
    MappingJobListSerializer,
    MappingJobSerializer,
    MappingSummarySerializer,
    RunMappingRequestSerializer,
    RunMappingResponseSerializer,
    TopicsResponseSerializer,
)
from mapping.tasks import run_mapping_job

DEFAULT_ENTITY_LIMIT = 50
MAX_ENTITY_LIMIT = 500
DEFAULT_COOC_LIMIT = 100
MAX_COOC_LIMIT = 1000
DEFAULT_JOB_LIMIT = 50
MAX_JOB_LIMIT = 500
DEFAULT_SUMMARY_TOPIC_LIMIT = 10
DEFAULT_SUMMARY_ENTITY_LIMIT = 20
DEFAULT_SUMMARY_COOC_LIMIT = 30

JOB_NOT_FOUND = {"detail": "job not found"}


def _owned_jobs(request: Request):
    """MappingJobs whose project belongs to the requesting user."""
    return MappingJob.objects.filter(project__owner=request.user)


def _serialize_job(job: MappingJob) -> dict:
    return {
        "id": job.id,
        "status": job.status,
        "created_at": job.created_at,
        "finished_at": job.finished_at,
        "document_filter": job.document_filter or {},
        "stats": job.stats or {},
        "error": job.error or "",
    }


@extend_schema(tags=["Mapping"])
class TopicsView(APIView):
    @extend_schema(
        operation_id="mapping_topics",
        description=(
            "List topics (clusters) produced by a mapping job. "
            "If `job_id` is omitted, returns topics of the latest successful job."
        ),
        parameters=[
            OpenApiParameter(name="project_id", required=True, type=int),
            OpenApiParameter(name="job_id", required=False, type=int),
        ],
        responses=TopicsResponseSerializer,
    )
    def get(self, request: Request) -> Response:
        project = require_owned_project(request)

        job_id = request.query_params.get("job_id")
        if job_id is not None:
            try:
                job = _owned_jobs(request).get(pk=int(job_id), project=project)
            except MappingJob.DoesNotExist, ValueError:
                return Response(JOB_NOT_FOUND, status=status.HTTP_404_NOT_FOUND)
        else:
            job = (
                _owned_jobs(request)
                .filter(project=project, status=MappingJob.Status.SUCCESS)
                .order_by(F("finished_at").desc(nulls_last=True), "-id")
                .first()
            )
            if job is None:
                return Response(
                    {"detail": "no successful mapping job yet"},
                    status=status.HTTP_404_NOT_FOUND,
                )

        clusters = Cluster.objects.filter(job=job).order_by("-size")
        payload = {
            "job_id": job.id,
            "job_status": job.status,
            "topics": [
                {
                    "id": c.id,
                    "job_id": job.id,
                    "label": c.label,
                    "keywords": c.keywords,
                    "size": c.size,
                }
                for c in clusters
            ],
        }
        return Response(
            TopicsResponseSerializer(payload).data, status=status.HTTP_200_OK
        )


@extend_schema(tags=["Mapping"])
class EntitiesView(APIView):
    @extend_schema(
        operation_id="mapping_entities",
        description=(
            "List extracted entities (methods/datasets/tasks/metrics) ranked by "
            "number of documents that mention them."
        ),
        parameters=[
            OpenApiParameter(name="project_id", required=True, type=int),
            OpenApiParameter(
                name="type",
                required=False,
                type=str,
                enum=[c.value for c in Entity.Type],
            ),
            OpenApiParameter(name="limit", required=False, type=int),
        ],
        responses=EntitiesResponseSerializer,
    )
    def get(self, request: Request) -> Response:
        project = require_owned_project(request)

        entity_type = request.query_params.get("type")
        if entity_type is not None and entity_type not in {
            c.value for c in Entity.Type
        }:
            return Response(
                {"detail": f"invalid entity type {entity_type!r}"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            limit = int(request.query_params.get("limit", DEFAULT_ENTITY_LIMIT))
        except ValueError:
            return Response(
                {"detail": "limit must be an integer"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        limit = max(1, min(limit, MAX_ENTITY_LIMIT))

        # Rank entities by how many of the project's documents mention them.
        in_corpus = Q(documents__projects=project)
        qs = Entity.objects.filter(in_corpus)
        if entity_type:
            qs = qs.filter(type=entity_type)
        qs = (
            qs.annotate(
                document_count=Count("documents", filter=in_corpus, distinct=True)
            )
            .filter(document_count__gt=0)
            .order_by("-document_count", "normalized_name")
        )

        entities = [
            {
                "id": e.id,
                "type": e.type,
                "name": e.name,
                "normalized_name": e.normalized_name,
                "document_count": e.document_count,
            }
            for e in qs[:limit]
        ]
        payload = {
            "type": entity_type,
            "total": qs.count(),
            "entities": entities,
        }
        return Response(
            EntitiesResponseSerializer(payload).data, status=status.HTTP_200_OK
        )


@extend_schema(tags=["Mapping"])
class CoOccurrencesView(APIView):
    @extend_schema(
        operation_id="mapping_cooccurrences",
        description=(
            "List co-occurrence edges between entities for a mapping job. "
            "If `job_id` is omitted, returns edges of the latest successful job."
        ),
        parameters=[
            OpenApiParameter(name="project_id", required=True, type=int),
            OpenApiParameter(name="job_id", required=False, type=int),
            OpenApiParameter(name="min_weight", required=False, type=int),
            OpenApiParameter(name="limit", required=False, type=int),
        ],
        responses=CoOccurrencesResponseSerializer,
    )
    def get(self, request: Request) -> Response:
        project = require_owned_project(request)

        job_id = request.query_params.get("job_id")
        if job_id is not None:
            try:
                job = _owned_jobs(request).get(pk=int(job_id), project=project)
            except MappingJob.DoesNotExist, ValueError:
                return Response(JOB_NOT_FOUND, status=status.HTTP_404_NOT_FOUND)
        else:
            job = (
                _owned_jobs(request)
                .filter(
                    project=project,
                    status=MappingJob.Status.SUCCESS,
                    cooccurrences__isnull=False,
                )
                .order_by(F("finished_at").desc(nulls_last=True), "-id")
                .distinct()
                .first()
            )
            if job is None:
                return Response(
                    {"detail": "no successful cooccurrence job yet"},
                    status=status.HTTP_404_NOT_FOUND,
                )

        try:
            min_weight = int(request.query_params.get("min_weight", 1))
            limit = int(request.query_params.get("limit", DEFAULT_COOC_LIMIT))
        except ValueError:
            return Response(
                {"detail": "min_weight and limit must be integers"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        limit = max(1, min(limit, MAX_COOC_LIMIT))

        qs = (
            CoOccurrence.objects.filter(job=job, weight__gte=min_weight)
            .select_related("entity_a", "entity_b")
            .order_by("-weight", "id")
        )
        edges = [
            {
                "entity_a": {
                    "id": e.entity_a_id,
                    "type": e.entity_a.type,
                    "name": e.entity_a.name,
                },
                "entity_b": {
                    "id": e.entity_b_id,
                    "type": e.entity_b.type,
                    "name": e.entity_b.name,
                },
                "weight": e.weight,
            }
            for e in qs[:limit]
        ]
        payload = {"job_id": job.id, "total": qs.count(), "edges": edges}
        return Response(
            CoOccurrencesResponseSerializer(payload).data,
            status=status.HTTP_200_OK,
        )


@extend_schema(tags=["Mapping"])
class RunMappingView(APIView):
    @extend_schema(
        operation_id="mapping_run",
        description=(
            "Create a new MappingJob and enqueue the mapping pipeline task "
            "(embed → cluster → extract → co-occurrences). Returns 202 "
            "immediately with the job_id; clients should poll "
            "/api/mapping/jobs/{id}/ for progress."
        ),
        request=RunMappingRequestSerializer,
        responses={202: RunMappingResponseSerializer},
    )
    def post(self, request: Request) -> Response:
        serializer = RunMappingRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        project = get_owned_project(request, data["project_id"])

        job = MappingJob.objects.create(
            project=project,
            status=MappingJob.Status.PENDING,
            document_filter={
                "sources": data.get("sources"),
                "limit": data.get("limit"),
            },
        )
        task_kwargs = {"job_id": job.id}
        if "model" in data:
            task_kwargs["model_name"] = data["model"]
        if "min_topic_size" in data:
            task_kwargs["min_topic_size"] = data["min_topic_size"]
        if "top_n_words" in data:
            task_kwargs["top_n_words"] = data["top_n_words"]

        async_result = run_mapping_job.delay(**task_kwargs)
        payload = {
            "job_id": job.id,
            "status": job.status,
            "task_id": getattr(async_result, "id", None),
        }
        return Response(
            RunMappingResponseSerializer(payload).data,
            status=status.HTTP_202_ACCEPTED,
        )


@extend_schema(tags=["Mapping"])
class MappingJobsView(APIView):
    @extend_schema(
        operation_id="mapping_jobs_list",
        description="List mapping jobs for a project (most recent first).",
        parameters=[
            OpenApiParameter(name="project_id", required=True, type=int),
            OpenApiParameter(name="limit", required=False, type=int),
            OpenApiParameter(
                name="status",
                required=False,
                type=str,
                enum=[c.value for c in MappingJob.Status],
            ),
        ],
        responses=MappingJobListSerializer,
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
            if status_filter not in {c.value for c in MappingJob.Status}:
                return Response(
                    {"detail": f"invalid status {status_filter!r}"},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            qs = qs.filter(status=status_filter)

        jobs = [_serialize_job(j) for j in qs[:limit]]
        payload = {"total": qs.count(), "jobs": jobs}
        return Response(
            MappingJobListSerializer(payload).data, status=status.HTTP_200_OK
        )


def _top_entities_for_job(job: MappingJob, entity_type: str, limit: int) -> list[dict]:
    doc_ids = (job.document_filter or {}).get("document_ids") or []
    qs = (
        Entity.objects.filter(type=entity_type, documententity__document_id__in=doc_ids)
        .annotate(document_count=Count("documententity__document_id", distinct=True))
        .order_by("-document_count", "normalized_name")[:limit]
    )
    return [
        {
            "id": e.id,
            "type": e.type,
            "name": e.name,
            "document_count": e.document_count,
        }
        for e in qs
    ]


@extend_schema(tags=["Mapping"])
class MappingJobSummaryView(APIView):
    @extend_schema(
        operation_id="mapping_job_summary",
        description=(
            "Consolidated output of a mapping job: top topics, top entities "
            "per type, and top co-occurrence edges — the payload consumed by "
            "the gap-detection agent."
        ),
        parameters=[
            OpenApiParameter(name="topics_limit", required=False, type=int),
            OpenApiParameter(name="entities_limit", required=False, type=int),
            OpenApiParameter(name="cooc_limit", required=False, type=int),
        ],
        responses={200: MappingSummarySerializer, 404: None},
    )
    def get(self, request: Request, job_id: int) -> Response:
        try:
            job = _owned_jobs(request).get(pk=job_id)
        except MappingJob.DoesNotExist:
            return Response(JOB_NOT_FOUND, status=status.HTTP_404_NOT_FOUND)

        try:
            topics_limit = int(
                request.query_params.get("topics_limit", DEFAULT_SUMMARY_TOPIC_LIMIT)
            )
            entities_limit = int(
                request.query_params.get("entities_limit", DEFAULT_SUMMARY_ENTITY_LIMIT)
            )
            cooc_limit = int(
                request.query_params.get("cooc_limit", DEFAULT_SUMMARY_COOC_LIMIT)
            )
        except ValueError:
            return Response(
                {"detail": "limit parameters must be integers"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        topics_limit = max(1, min(topics_limit, 100))
        entities_limit = max(1, min(entities_limit, 200))
        cooc_limit = max(1, min(cooc_limit, 500))

        topics = [
            {
                "id": c.id,
                "label": c.label,
                "keywords": c.keywords,
                "size": c.size,
            }
            for c in Cluster.objects.filter(job=job).order_by("-size")[:topics_limit]
        ]

        cooc_qs = (
            CoOccurrence.objects.filter(job=job)
            .select_related("entity_a", "entity_b")
            .order_by("-weight", "id")[:cooc_limit]
        )
        cooccurrences = [
            {
                "entity_a": {
                    "id": e.entity_a_id,
                    "type": e.entity_a.type,
                    "name": e.entity_a.name,
                },
                "entity_b": {
                    "id": e.entity_b_id,
                    "type": e.entity_b.type,
                    "name": e.entity_b.name,
                },
                "weight": e.weight,
            }
            for e in cooc_qs
        ]

        payload = {
            "job_id": job.id,
            "status": job.status,
            "stats": job.stats or {},
            "topics": topics,
            "top_methods": _top_entities_for_job(
                job, Entity.Type.METHOD, entities_limit
            ),
            "top_datasets": _top_entities_for_job(
                job, Entity.Type.DATASET, entities_limit
            ),
            "top_tasks": _top_entities_for_job(job, Entity.Type.TASK, entities_limit),
            "top_metrics": _top_entities_for_job(
                job, Entity.Type.METRIC, entities_limit
            ),
            "top_cooccurrences": cooccurrences,
        }
        return Response(
            MappingSummarySerializer(payload).data, status=status.HTTP_200_OK
        )


@extend_schema(tags=["Mapping"])
class MappingJobDetailView(APIView):
    @extend_schema(
        operation_id="mapping_job_detail",
        description="Retrieve a single mapping job with full stats and error.",
        responses={200: MappingJobSerializer, 404: None},
    )
    def get(self, request: Request, job_id: int) -> Response:
        try:
            job = _owned_jobs(request).get(pk=job_id)
        except MappingJob.DoesNotExist:
            return Response(JOB_NOT_FOUND, status=status.HTTP_404_NOT_FOUND)
        return Response(
            MappingJobSerializer(_serialize_job(job)).data,
            status=status.HTTP_200_OK,
        )
