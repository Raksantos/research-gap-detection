from __future__ import annotations

from drf_spectacular.utils import OpenApiParameter, extend_schema
from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from mapping.models import Cluster, MappingJob
from mapping.serializers import TopicsResponseSerializer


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
