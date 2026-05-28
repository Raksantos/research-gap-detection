from django.urls import path

from agents.views import (
    AgentRunDetailView,
    AgentRunListCreateView,
    AgentRunResumeView,
)

urlpatterns = [
    path("runs/", AgentRunListCreateView.as_view(), name="agent-runs"),
    path("runs/<uuid:run_id>/", AgentRunDetailView.as_view(), name="agent-run-detail"),
    path(
        "runs/<uuid:run_id>/resume/",
        AgentRunResumeView.as_view(),
        name="agent-run-resume",
    ),
]
