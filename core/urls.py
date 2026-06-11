from django.contrib import admin
from django.urls import include, path
from drf_spectacular.views import (
    SpectacularAPIView,
    SpectacularRedocView,
    SpectacularSwaggerView,
)

BASE_URL = "api/"  # Base URL for all API endpoints

urlpatterns = [
    path("admin/", admin.site.urls),
    path(f"{BASE_URL}auth/", include("accounts.urls")),
    path(f"{BASE_URL}projects/", include("projects.urls")),
    path(f"{BASE_URL}ingest/", include("ingestion.urls")),
    path(f"{BASE_URL}mapping/", include("mapping.urls")),
    path(f"{BASE_URL}gaps/", include("gaps.urls")),
    path(f"{BASE_URL}feasibility/", include("feasibility.urls")),
    path(f"{BASE_URL}agents/", include("agents.urls")),
    path(f"{BASE_URL}evaluation/", include("evaluation.urls")),
    path(f"{BASE_URL}schema/", SpectacularAPIView.as_view(), name="schema"),
    path(
        f"{BASE_URL}docs/",
        SpectacularSwaggerView.as_view(url_name="schema"),
        name="swagger-ui",
    ),
    path(
        f"{BASE_URL}redoc/",
        SpectacularRedocView.as_view(url_name="schema"),
        name="redoc",
    ),
]
