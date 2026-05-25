from __future__ import annotations

from django.shortcuts import get_object_or_404
from rest_framework.exceptions import ValidationError
from rest_framework.request import Request

from projects.models import Project


def get_owned_project(request: Request, project_id: int) -> Project:
    """Return the request user's project or raise 404.

    Scoping by owner means another user's project is indistinguishable from a
    missing one, so existence never leaks across accounts.
    """
    return get_object_or_404(Project, pk=project_id, owner=request.user)


def require_owned_project(request: Request) -> Project:
    """Resolve the owned project from the required ?project_id= query param.

    Raises 400 when the param is missing or non-integer, 404 when it does not
    name one of the requesting user's projects.
    """
    raw = request.query_params.get("project_id")
    if raw is None:
        raise ValidationError({"project_id": "This query parameter is required."})
    try:
        project_id = int(raw)
    except TypeError, ValueError:
        raise ValidationError({"project_id": "Must be an integer."})
    return get_owned_project(request, project_id)
