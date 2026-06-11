from django.urls import path

from evaluation.views import (
    EvaluateView,
    EvaluationRunDetailView,
    EvaluationRunsView,
    ExpertLabelsView,
)

app_name = "evaluation"

urlpatterns = [
    path("run/", EvaluateView.as_view(), name="evaluation-run"),
    path("runs/", EvaluationRunsView.as_view(), name="evaluation-runs"),
    path(
        "runs/<int:run_id>/",
        EvaluationRunDetailView.as_view(),
        name="evaluation-run-detail",
    ),
    path("labels/", ExpertLabelsView.as_view(), name="evaluation-labels"),
]
