from django.urls import path

from mapping.views import (
    CoOccurrencesView,
    EntitiesView,
    MappingJobDetailView,
    MappingJobsView,
    MappingJobSummaryView,
    RunMappingView,
    TopicsView,
)

urlpatterns = [
    path("topics/", TopicsView.as_view(), name="mapping-topics"),
    path("entities/", EntitiesView.as_view(), name="mapping-entities"),
    path(
        "cooccurrences/",
        CoOccurrencesView.as_view(),
        name="mapping-cooccurrences",
    ),
    path("run/", RunMappingView.as_view(), name="mapping-run"),
    path("jobs/", MappingJobsView.as_view(), name="mapping-jobs"),
    path(
        "jobs/<int:job_id>/",
        MappingJobDetailView.as_view(),
        name="mapping-job-detail",
    ),
    path(
        "jobs/<int:job_id>/summary/",
        MappingJobSummaryView.as_view(),
        name="mapping-job-summary",
    ),
]
