from django.urls import path

from mapping.views import CoOccurrencesView, EntitiesView, TopicsView

urlpatterns = [
    path("topics/", TopicsView.as_view(), name="mapping-topics"),
    path("entities/", EntitiesView.as_view(), name="mapping-entities"),
    path(
        "cooccurrences/",
        CoOccurrencesView.as_view(),
        name="mapping-cooccurrences",
    ),
]
