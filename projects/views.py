from __future__ import annotations

from django.shortcuts import get_object_or_404
from drf_spectacular.utils import extend_schema
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from projects.models import Project
from projects.serializers import ProjectSerializer


@extend_schema(tags=["Projects"])
class ProjectsView(APIView):
    permission_classes = [IsAuthenticated]

    @extend_schema(
        responses={200: ProjectSerializer(many=True)},
        operation_id="projects_list",
        description="List the authenticated user's projects.",
    )
    def get(self, request: Request) -> Response:
        projects = Project.objects.filter(owner=request.user)
        return Response(ProjectSerializer(projects, many=True).data)

    @extend_schema(
        request=ProjectSerializer,
        responses={201: ProjectSerializer},
        operation_id="projects_create",
        description="Create a project owned by the authenticated user.",
    )
    def post(self, request: Request) -> Response:
        serializer = ProjectSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        project = serializer.save(owner=request.user)
        return Response(
            ProjectSerializer(project).data, status=status.HTTP_201_CREATED
        )


@extend_schema(tags=["Projects"])
class ProjectDetailView(APIView):
    permission_classes = [IsAuthenticated]

    def _get_object(self, request: Request, project_id: int) -> Project:
        # Scoped by owner: another user's project is indistinguishable from a
        # missing one (404), so existence never leaks across accounts.
        return get_object_or_404(Project, pk=project_id, owner=request.user)

    @extend_schema(
        responses={200: ProjectSerializer},
        operation_id="projects_retrieve",
        description="Retrieve one of the authenticated user's projects.",
    )
    def get(self, request: Request, project_id: int) -> Response:
        project = self._get_object(request, project_id)
        return Response(ProjectSerializer(project).data)

    @extend_schema(
        request=ProjectSerializer,
        responses={200: ProjectSerializer},
        operation_id="projects_update",
        description="Update one of the authenticated user's projects.",
    )
    def patch(self, request: Request, project_id: int) -> Response:
        project = self._get_object(request, project_id)
        serializer = ProjectSerializer(project, data=request.data, partial=True)
        serializer.is_valid(raise_exception=True)
        serializer.save()
        return Response(ProjectSerializer(project).data)

    @extend_schema(
        responses={204: None},
        operation_id="projects_delete",
        description="Delete one of the authenticated user's projects.",
    )
    def delete(self, request: Request, project_id: int) -> Response:
        project = self._get_object(request, project_id)
        project.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)
