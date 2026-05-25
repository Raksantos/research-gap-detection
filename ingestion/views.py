from __future__ import annotations

from dataclasses import asdict

from drf_spectacular.utils import extend_schema
from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from ingestion.filters import DocumentFilter
from ingestion.serializers import (
    SearchRequestSerializer,
    SearchResponseSerializer,
)
from ingestion.services import SearchRequest, run_search
from projects.scoping import get_owned_project


@extend_schema(
    tags=["Ingestion"],
)
class SearchView(APIView):
    @extend_schema(
        request=SearchRequestSerializer,
        responses=SearchResponseSerializer,
        operation_id="ingestion_search",
        description=(
            "Run a query against the configured corpus sources (OpenAlex, "
            "arXiv), normalize, filter, deduplicate and optionally persist."
        ),
    )
    def post(self, request: Request) -> Response:
        serializer = SearchRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        project = get_owned_project(request, data["project_id"])

        doc_filter = DocumentFilter(
            year_min=data.get("year_min"),
            year_max=data.get("year_max"),
            require_abstract=data.get("require_abstract", False),
        )
        req = SearchRequest(
            query=data["query"],
            project=project,
            sources=list(data.get("sources") or []),
            limit=data["limit"],
            dedupe=data["dedupe"],
            persist=data["persist"],
            doc_filter=doc_filter,
        )
        result = run_search(req)

        payload = {
            "documents": [asdict(d) for d in result.documents],
            "per_source_counts": result.per_source_counts,
            "filtered_out": result.filtered_out,
            "duplicates_collapsed": result.duplicates_collapsed,
            "persisted": result.persisted,
        }
        response = SearchResponseSerializer(payload)
        return Response(response.data, status=status.HTTP_200_OK)
