from __future__ import annotations

from django.db.models import Count

from drf_spectacular.utils import OpenApiParameter, extend_schema
from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from mapping.models import Cluster, CoOccurrence, Entity, MappingJob
from mapping.serializers import (
    CoOccurrencesResponseSerializer,
    EntitiesResponseSerializer,
    TopicsResponseSerializer,
)

DEFAULT_ENTITY_LIMIT = 50
MAX_ENTITY_LIMIT = 500
DEFAULT_COOC_LIMIT = 100
MAX_COOC_LIMIT = 1000


@extend_schema(tags=["Mapping"])
class TopicsView(APIView):
    @extend_schema(
        operation_id="mapping_topics",
        description=(
            "List topics (clusters) produced by a mapping job. "
            "If `job_id` is omitted, returns topics of the latest successful job."
        ),
        parameters=[
            OpenApiParameter(name="job_id", required=False, type=int),
        ],
        responses=TopicsResponseSerializer,
    )
    def get(self, request: Request) -> Response:
        job_id = request.query_params.get("job_id")
        if job_id is not None:
            try:
                job = MappingJob.objects.get(pk=int(job_id))
            except (MappingJob.DoesNotExist, ValueError):
                return Response(
                    {"detail": "job not found"}, status=status.HTTP_404_NOT_FOUND
                )
        else:
            job = (
                MappingJob.objects.filter(status=MappingJob.Status.SUCCESS)
                .order_by("-finished_at")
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

        qs = Entity.objects.all()
        if entity_type:
            qs = qs.filter(type=entity_type)
        qs = qs.annotate(document_count=Count("documents")).order_by(
            "-document_count", "normalized_name"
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
            OpenApiParameter(name="job_id", required=False, type=int),
            OpenApiParameter(name="min_weight", required=False, type=int),
            OpenApiParameter(name="limit", required=False, type=int),
        ],
        responses=CoOccurrencesResponseSerializer,
    )
    def get(self, request: Request) -> Response:
        job_id = request.query_params.get("job_id")
        if job_id is not None:
            try:
                job = MappingJob.objects.get(pk=int(job_id))
            except (MappingJob.DoesNotExist, ValueError):
                return Response(
                    {"detail": "job not found"}, status=status.HTTP_404_NOT_FOUND
                )
        else:
            job = (
                MappingJob.objects.filter(
                    status=MappingJob.Status.SUCCESS, cooccurrences__isnull=False
                )
                .order_by("-finished_at")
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
