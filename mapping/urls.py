from django.urls import path

from mapping.views import TopicsView

urlpatterns = [
    path("topics/", TopicsView.as_view(), name="mapping-topics"),
]
