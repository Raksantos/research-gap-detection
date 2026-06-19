from __future__ import annotations

from drf_spectacular.utils import OpenApiParameter, extend_schema
from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from feasibility.models import FeasibilityAssessment
from feasibility.serializers import (
    FeasibilityAssessmentSerializer,
    FeasibilityAssessRequestSerializer,
    FeasibilityAssessResponseSerializer,
)
from feasibility.services.common import normalize_weights
from feasibility.services.pipeline import build_gateway, run_feasibility_assessment
from gaps.models import Gap, GapDetectionJob


JOB_NOT_FOUND = {"detail": "gap detection job not found"}
ASSESSMENT_NOT_FOUND = {"detail": "feasibility assessment not found"}


def _serialize_assessment(assessment: FeasibilityAssessment) -> dict:
    gap = assessment.gap
    return {
        "gap_id": assessment.gap_id,
        "gap_detection_job_id": gap.job_id,
        "overall_score": assessment.overall_score,
        "dataset_score": assessment.dataset_score,
        "benchmark_score": assessment.benchmark_score,
        "framework_score": assessment.framework_score,
        "cost_score": assessment.cost_score,
        "complexity_score": assessment.complexity_score,
        "maturity_score": assessment.maturity_score,
        "cost_tier": assessment.cost_tier,
        "complexity_tier": assessment.complexity_tier,
        "maturity_tier": assessment.maturity_tier,
        "matched_datasets": assessment.matched_datasets or [],
        "matched_benchmarks": assessment.matched_benchmarks or [],
        "matched_frameworks": assessment.matched_frameworks or [],
        "justification": assessment.justification or "",
        "is_attackable": assessment.is_attackable,
        "attackable_reasoning": assessment.attackable_reasoning or "",
        "area_constraints": assessment.area_constraints or {},
        "llm_model": assessment.llm_model,
        "config": assessment.config or {},
        "llm_raw": assessment.llm_raw or {},
        "updated_at": assessment.updated_at,
    }


@extend_schema(tags=["Feasibility"])
class RunFeasibilityAssessmentView(APIView):
    @extend_schema(
        operation_id="feasibility_assess",
        description="Synchronously assess feasibility for gaps in a gap-detection job.",
        request=FeasibilityAssessRequestSerializer,
        responses={200: FeasibilityAssessResponseSerializer, 404: None},
    )
    def post(self, request: Request) -> Response:
        serializer = FeasibilityAssessRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        job_id = data["gap_detection_job_id"]
        try:
            detection_job = GapDetectionJob.objects.filter(
                project__owner=request.user
            ).get(pk=job_id)
        except GapDetectionJob.DoesNotExist:
            return Response(JOB_NOT_FOUND, status=status.HTTP_404_NOT_FOUND)

        if detection_job.status != GapDetectionJob.Status.SUCCESS:
            return Response(
                {
                    "detail": (
                        f"gap detection job {job_id} is in status "
                        f"{detection_job.status!r}; must be 'success' to "
                        "run feasibility assessment"
                    )
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            weights = normalize_weights(data.get("weights"))
        except ValueError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)

        gateway = build_gateway(data.get("llm_model"))
        assessments = run_feasibility_assessment(
            job_id,
            weights=weights,
            max_gaps=data.get("max_gaps"),
            gateway=gateway,
            force_refresh=data.get("force_refresh", False),
        )
        payload = {
            "gap_detection_job_id": job_id,
            "assessed_count": len(assessments),
            "weights": weights,
            "assessments": [_serialize_assessment(a) for a in assessments],
        }
        return Response(
            FeasibilityAssessResponseSerializer(payload).data,
            status=status.HTTP_200_OK,
        )


@extend_schema(tags=["Feasibility"])
class FeasibilityAssessmentListView(APIView):
    @extend_schema(
        operation_id="feasibility_list",
        description="List feasibility assessments ordered by descending overall score.",
        parameters=[
            OpenApiParameter(name="gap_detection_job_id", required=False, type=int),
            OpenApiParameter(name="limit", required=False, type=int),
            OpenApiParameter(name="cost_tier", required=False, type=str),
            OpenApiParameter(name="complexity_tier", required=False, type=str),
        ],
        responses=FeasibilityAssessmentSerializer(many=True),
    )
    def get(self, request: Request) -> Response:
        qs = (
            FeasibilityAssessment.objects.filter(gap__job__project__owner=request.user)
            .select_related("gap")
            .order_by("-overall_score", "gap_id")
        )
        job_id = request.query_params.get("gap_detection_job_id")
        if job_id is not None:
            try:
                qs = qs.filter(gap__job_id=int(job_id))
            except ValueError:
                return Response(
                    {"detail": "gap_detection_job_id must be an integer"},
                    status=status.HTTP_400_BAD_REQUEST,
                )

        for field in ("cost_tier", "complexity_tier"):
            value = request.query_params.get(field)
            if value is not None:
                if value not in {"low", "med", "high"}:
                    return Response(
                        {"detail": f"invalid {field} {value!r}"},
                        status=status.HTTP_400_BAD_REQUEST,
                    )
                qs = qs.filter(**{field: value})

        try:
            limit = int(request.query_params.get("limit", "100"))
        except ValueError:
            return Response(
                {"detail": "limit must be an integer"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        limit = max(1, min(limit, 500))
        return Response(
            FeasibilityAssessmentSerializer(
                [_serialize_assessment(a) for a in qs[:limit]], many=True
            ).data,
            status=status.HTTP_200_OK,
        )


@extend_schema(tags=["Feasibility"])
class FeasibilityAssessmentDetailView(APIView):
    @extend_schema(
        operation_id="feasibility_detail",
        description="Retrieve feasibility assessment for a single gap.",
        responses={200: FeasibilityAssessmentSerializer, 404: None},
    )
    def get(self, request: Request, gap_id: int) -> Response:
        if not Gap.objects.filter(pk=gap_id, job__project__owner=request.user).exists():
            return Response(
                {"detail": "gap not found"}, status=status.HTTP_404_NOT_FOUND
            )
        try:
            assessment = (
                FeasibilityAssessment.objects.filter(
                    gap__job__project__owner=request.user
                )
                .select_related("gap")
                .get(gap_id=gap_id)
            )
        except FeasibilityAssessment.DoesNotExist:
            return Response(ASSESSMENT_NOT_FOUND, status=status.HTTP_404_NOT_FOUND)
        return Response(
            FeasibilityAssessmentSerializer(_serialize_assessment(assessment)).data,
            status=status.HTTP_200_OK,
        )
