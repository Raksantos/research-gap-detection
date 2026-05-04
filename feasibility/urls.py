from django.urls import path

from feasibility.views import (
    FeasibilityAssessmentDetailView,
    FeasibilityAssessmentListView,
    RunFeasibilityAssessmentView,
)

urlpatterns = [
    path("assess/", RunFeasibilityAssessmentView.as_view(), name="feasibility-assess"),
    path("", FeasibilityAssessmentListView.as_view(), name="feasibility-list"),
    path(
        "<int:gap_id>/",
        FeasibilityAssessmentDetailView.as_view(),
        name="feasibility-detail",
    ),
]
