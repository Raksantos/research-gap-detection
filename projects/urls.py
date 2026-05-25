from django.urls import path

from projects.views import ProjectDetailView, ProjectsView

urlpatterns = [
    path("", ProjectsView.as_view(), name="projects-list"),
    path(
        "<int:project_id>/",
        ProjectDetailView.as_view(),
        name="projects-detail",
    ),
]
