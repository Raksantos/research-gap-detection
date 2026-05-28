from django.urls import path

from ingestion.views import (
    IngestionJobDetailView,
    IngestionJobsView,
    RunIngestionView,
    SearchView,
)

urlpatterns = [
    path("search/", SearchView.as_view(), name="ingestion-search"),
    path("run/", RunIngestionView.as_view(), name="ingestion-run"),
    path("jobs/", IngestionJobsView.as_view(), name="ingestion-jobs"),
    path(
        "jobs/<int:job_id>/",
        IngestionJobDetailView.as_view(),
        name="ingestion-job-detail",
    ),
]
