"""Test helpers for building owners and projects.

Not named ``test*`` so the Django test runner does not collect it.
"""

from __future__ import annotations

import uuid

from django.contrib.auth import get_user_model

from projects.models import Project


def make_user(**kwargs):
    """Create a throwaway user with a unique username."""
    User = get_user_model()
    username = kwargs.pop("username", f"u-{uuid.uuid4().hex[:10]}")
    kwargs.setdefault("password", "pw-test-12345")
    return User.objects.create_user(username=username, **kwargs)


def make_project(owner=None, name="Test Project", **kwargs) -> Project:
    """Create a project (and its owner, if not given). ``project.owner`` is the
    user to authenticate API tests with."""
    owner = owner or make_user()
    return Project.objects.create(owner=owner, name=name, **kwargs)
