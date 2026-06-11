from __future__ import annotations

from drf_spectacular.utils import OpenApiParameter, extend_schema
from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from evaluation.models import EvaluationRun, ExpertLabel
from evaluation.serializers import (
    EvaluateRequestSerializer,
    EvaluationResultSerializer,
    EvaluationRunListSerializer,
    ExpertLabelBulkSerializer,
    ExpertLabelListSerializer,
)
from evaluation.services import evaluate_job
from gaps.models import Gap, GapDetectionJob

DEFAULT_LIMIT = 50
MAX_LIMIT = 500

JOB_NOT_FOUND = {"detail": "gap detection job not found"}


def _owned_jobs(request: Request):
    return GapDetectionJob.objects.filter(project__owner=request.user)


def _serialize_label(label: ExpertLabel) -> dict:
    return {
        "id": label.id,
        "gap_id": label.gap_id,
        "evaluator_id": label.evaluator_id,
        "relevance": label.relevance,
        "is_plausible": label.is_plausible,
        "is_novel": label.is_novel,
        "is_trivial": label.is_trivial,
        "notes": label.notes or "",
        "created_at": label.created_at,
        "updated_at": label.updated_at,
    }


@extend_schema(tags=["Evaluation"])
class EvaluateView(APIView):
    @extend_schema(
        operation_id="evaluation_run",
        description=(
            "Compute and persist the evaluation metrics table for a "
            "gap-detection job: how far each baseline/ablation diverges from "
            "the full system (no labels needed), plus rank correlation and "
            "precision/recall against expert labels when they exist "
            "(paper Section VIII)."
        ),
        request=EvaluateRequestSerializer,
        responses={201: EvaluationResultSerializer, 404: None},
    )
    def post(self, request: Request) -> Response:
        serializer = EvaluateRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        try:
            job = _owned_jobs(request).get(pk=data["gap_detection_job_id"])
        except GapDetectionJob.DoesNotExist:
            return Response(JOB_NOT_FOUND, status=status.HTTP_404_NOT_FOUND)

        kwargs: dict = {}
        if "k_values" in data:
            kwargs["k_values"] = data["k_values"]
        if "min_relevance" in data:
            kwargs["min_relevance"] = data["min_relevance"]
        if "max_trivial_fraction" in data:
            kwargs["max_trivial_fraction"] = data["max_trivial_fraction"]

        result = evaluate_job(job, **kwargs)
        return Response(result, status=status.HTTP_201_CREATED)


@extend_schema(tags=["Evaluation"])
class EvaluationRunsView(APIView):
    @extend_schema(
        operation_id="evaluation_runs_list",
        description="List evaluation runs for a gap-detection job (newest first).",
        parameters=[
            OpenApiParameter(name="gap_detection_job_id", required=True, type=int),
            OpenApiParameter(name="limit", required=False, type=int),
        ],
        responses={200: EvaluationRunListSerializer, 404: None},
    )
    def get(self, request: Request) -> Response:
        job_id = request.query_params.get("gap_detection_job_id")
        if job_id is None:
            return Response(
                {"detail": "gap_detection_job_id is required"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        try:
            job = _owned_jobs(request).get(pk=int(job_id))
        except (ValueError, GapDetectionJob.DoesNotExist):
            return Response(JOB_NOT_FOUND, status=status.HTTP_404_NOT_FOUND)

        try:
            limit = int(request.query_params.get("limit", DEFAULT_LIMIT))
        except ValueError:
            return Response(
                {"detail": "limit must be an integer"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        limit = max(1, min(limit, MAX_LIMIT))

        qs = EvaluationRun.objects.filter(job=job).order_by("-created_at", "-id")
        runs = [
            {
                "id": r.id,
                "job_id": r.job_id,
                "total_gaps": r.total_gaps,
                "labeled_gaps": r.labeled_gaps,
                "created_at": r.created_at,
            }
            for r in qs[:limit]
        ]
        payload = {"total": qs.count(), "runs": runs}
        return Response(
            EvaluationRunListSerializer(payload).data, status=status.HTTP_200_OK
        )


@extend_schema(tags=["Evaluation"])
class EvaluationRunDetailView(APIView):
    @extend_schema(
        operation_id="evaluation_run_detail",
        description="Retrieve the full metrics table for a stored evaluation run.",
        responses={200: EvaluationResultSerializer, 404: None},
    )
    def get(self, request: Request, run_id: int) -> Response:
        try:
            run = EvaluationRun.objects.get(
                pk=run_id, job__project__owner=request.user
            )
        except EvaluationRun.DoesNotExist:
            return Response(
                {"detail": "evaluation run not found"},
                status=status.HTTP_404_NOT_FOUND,
            )
        # Return the stored metrics table top-level so this matches the shape
        # returned by POST /run/, with the run's own id/created_at merged in.
        payload = {**run.metrics, "id": run.id, "created_at": run.created_at}
        return Response(payload, status=status.HTTP_200_OK)


@extend_schema(tags=["Evaluation"])
class ExpertLabelsView(APIView):
    @extend_schema(
        operation_id="evaluation_labels_create",
        description=(
            "Upsert one or more expert labels for gaps, attributed to the "
            "requesting user. Re-labeling a gap overwrites that user's previous "
            "label (paper Section VIII.C expert validation)."
        ),
        request=ExpertLabelBulkSerializer,
        responses={200: ExpertLabelListSerializer, 404: None},
    )
    def post(self, request: Request) -> Response:
        serializer = ExpertLabelBulkSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        items = serializer.validated_data["labels"]

        gap_ids = {item["gap_id"] for item in items}
        owned = set(
            Gap.objects.filter(
                id__in=gap_ids, job__project__owner=request.user
            ).values_list("id", flat=True)
        )
        missing = gap_ids - owned
        if missing:
            return Response(
                {"detail": f"gaps not found or not owned: {sorted(missing)}"},
                status=status.HTTP_404_NOT_FOUND,
            )

        saved = []
        for item in items:
            label, _ = ExpertLabel.objects.update_or_create(
                gap_id=item["gap_id"],
                evaluator=request.user,
                defaults={
                    "relevance": item["relevance"],
                    "is_plausible": item["is_plausible"],
                    "is_novel": item["is_novel"],
                    "is_trivial": item["is_trivial"],
                    "notes": item["notes"],
                },
            )
            saved.append(_serialize_label(label))

        payload = {"total": len(saved), "labels": saved}
        return Response(
            ExpertLabelListSerializer(payload).data, status=status.HTTP_200_OK
        )

    @extend_schema(
        operation_id="evaluation_labels_list",
        description="List expert labels for a gap-detection job's gaps.",
        parameters=[
            OpenApiParameter(name="gap_detection_job_id", required=True, type=int),
        ],
        responses={200: ExpertLabelListSerializer, 404: None},
    )
    def get(self, request: Request) -> Response:
        job_id = request.query_params.get("gap_detection_job_id")
        if job_id is None:
            return Response(
                {"detail": "gap_detection_job_id is required"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        try:
            job = _owned_jobs(request).get(pk=int(job_id))
        except (ValueError, GapDetectionJob.DoesNotExist):
            return Response(JOB_NOT_FOUND, status=status.HTTP_404_NOT_FOUND)

        qs = ExpertLabel.objects.filter(gap__job=job).order_by("gap_id", "id")
        labels = [_serialize_label(label) for label in qs]
        payload = {"total": len(labels), "labels": labels}
        return Response(
            ExpertLabelListSerializer(payload).data, status=status.HTTP_200_OK
        )
