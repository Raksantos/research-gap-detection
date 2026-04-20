from django.urls import path

from ingestion.views import SearchView

urlpatterns = [
    path("search/", SearchView.as_view(), name="ingestion-search"),
]
