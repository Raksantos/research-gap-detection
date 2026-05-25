from __future__ import annotations

from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from projects.models import Project

User = get_user_model()


class ProjectApiTests(TestCase):
    def setUp(self):
        self.alice = User.objects.create_user(
            username="alice", password="s3cret-pass"
        )
        self.bob = User.objects.create_user(
            username="bob", password="s3cret-pass"
        )

    def _auth(self, username: str) -> dict:
        tokens = self.client.post(
            reverse("auth-token"),
            data={"username": username, "password": "s3cret-pass"},
            content_type="application/json",
        ).json()
        return {"HTTP_AUTHORIZATION": f"Bearer {tokens['access']}"}

    def test_list_requires_authentication(self):
        resp = self.client.get(reverse("projects-list"))
        self.assertEqual(resp.status_code, 401)

    def test_create_requires_authentication(self):
        resp = self.client.post(
            reverse("projects-list"),
            data={"name": "Nope"},
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 401)

    def test_create_sets_owner_from_request_user(self):
        resp = self.client.post(
            reverse("projects-list"),
            data={"name": "Gaps in ML", "description": "scoping"},
            content_type="application/json",
            **self._auth("alice"),
        )
        self.assertEqual(resp.status_code, 201)
        body = resp.json()
        self.assertEqual(body["name"], "Gaps in ML")
        self.assertNotIn("owner", body)
        project = Project.objects.get(pk=body["id"])
        self.assertEqual(project.owner, self.alice)

    def test_owner_payload_is_ignored(self):
        resp = self.client.post(
            reverse("projects-list"),
            data={"name": "Mine", "owner": self.bob.id},
            content_type="application/json",
            **self._auth("alice"),
        )
        self.assertEqual(resp.status_code, 201)
        project = Project.objects.get(pk=resp.json()["id"])
        self.assertEqual(project.owner, self.alice)

    def test_list_returns_only_own_projects(self):
        Project.objects.create(owner=self.alice, name="A1")
        Project.objects.create(owner=self.alice, name="A2")
        Project.objects.create(owner=self.bob, name="B1")

        resp = self.client.get(reverse("projects-list"), **self._auth("alice"))
        self.assertEqual(resp.status_code, 200)
        names = {p["name"] for p in resp.json()}
        self.assertEqual(names, {"A1", "A2"})

    def test_retrieve_own_project(self):
        project = Project.objects.create(owner=self.alice, name="A1")
        resp = self.client.get(
            reverse("projects-detail", args=[project.id]),
            **self._auth("alice"),
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["name"], "A1")

    def test_retrieve_other_users_project_returns_404(self):
        project = Project.objects.create(owner=self.bob, name="B1")
        resp = self.client.get(
            reverse("projects-detail", args=[project.id]),
            **self._auth("alice"),
        )
        self.assertEqual(resp.status_code, 404)

    def test_update_own_project(self):
        project = Project.objects.create(owner=self.alice, name="old")
        resp = self.client.patch(
            reverse("projects-detail", args=[project.id]),
            data={"name": "new"},
            content_type="application/json",
            **self._auth("alice"),
        )
        self.assertEqual(resp.status_code, 200)
        project.refresh_from_db()
        self.assertEqual(project.name, "new")

    def test_cannot_update_other_users_project(self):
        project = Project.objects.create(owner=self.bob, name="B1")
        resp = self.client.patch(
            reverse("projects-detail", args=[project.id]),
            data={"name": "hijacked"},
            content_type="application/json",
            **self._auth("alice"),
        )
        self.assertEqual(resp.status_code, 404)
        project.refresh_from_db()
        self.assertEqual(project.name, "B1")

    def test_delete_own_project(self):
        project = Project.objects.create(owner=self.alice, name="A1")
        resp = self.client.delete(
            reverse("projects-detail", args=[project.id]),
            **self._auth("alice"),
        )
        self.assertEqual(resp.status_code, 204)
        self.assertFalse(Project.objects.filter(pk=project.id).exists())

    def test_cannot_delete_other_users_project(self):
        project = Project.objects.create(owner=self.bob, name="B1")
        resp = self.client.delete(
            reverse("projects-detail", args=[project.id]),
            **self._auth("alice"),
        )
        self.assertEqual(resp.status_code, 404)
        self.assertTrue(Project.objects.filter(pk=project.id).exists())
