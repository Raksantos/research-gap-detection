from django.urls import path

from gaps.views import (
    GapDetailView,
    GapDetectionJobDetailView,
    GapDetectionJobGapsView,
    GapDetectionJobReportView,
    GapDetectionJobsView,
    RunGapDetectionView,
)

urlpatterns = [
    path("run/", RunGapDetectionView.as_view(), name="gaps-run"),
    path("jobs/", GapDetectionJobsView.as_view(), name="gaps-jobs"),
    path(
        "jobs/<int:job_id>/",
        GapDetectionJobDetailView.as_view(),
        name="gaps-job-detail",
    ),
    path(
        "jobs/<int:job_id>/gaps/",
        GapDetectionJobGapsView.as_view(),
        name="gaps-job-gaps",
    ),
    path(
        "jobs/<int:job_id>/report/",
        GapDetectionJobReportView.as_view(),
        name="gaps-job-report",
    ),
    path("<int:gap_id>/", GapDetailView.as_view(), name="gaps-gap-detail"),
]
