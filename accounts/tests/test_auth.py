from __future__ import annotations

from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

User = get_user_model()


class AuthFlowTests(TestCase):
    def test_register_creates_user(self):
        resp = self.client.post(
            reverse("auth-register"),
            data={
                "username": "alice",
                "email": "alice@example.com",
                "password": "s3cret-pass",
            },
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 201)
        body = resp.json()
        self.assertEqual(body["username"], "alice")
        self.assertNotIn("password", body)
        self.assertTrue(User.objects.filter(username="alice").exists())

    def test_register_rejects_duplicate_username(self):
        User.objects.create_user(username="bob", password="s3cret-pass")
        resp = self.client.post(
            reverse("auth-register"),
            data={"username": "bob", "password": "another-pass"},
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 400)

    def test_register_normalizes_username_case(self):
        resp = self.client.post(
            reverse("auth-register"),
            data={"username": "Rodrigo", "password": "s3cret-pass"},
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 201)
        self.assertEqual(resp.json()["username"], "rodrigo")
        # The normalized name is what a (case-sensitive) login will look up.
        self.assertTrue(User.objects.filter(username="rodrigo").exists())

    def test_register_rejects_case_insensitive_duplicate(self):
        User.objects.create_user(username="rodrigo", password="s3cret-pass")
        resp = self.client.post(
            reverse("auth-register"),
            data={"username": "Rodrigo", "password": "another-pass"},
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 400)

    def test_register_rejects_short_password(self):
        resp = self.client.post(
            reverse("auth-register"),
            data={"username": "carol", "password": "short"},
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 400)

    def test_token_obtain_and_me(self):
        User.objects.create_user(username="dave", password="s3cret-pass")
        token_resp = self.client.post(
            reverse("auth-token"),
            data={"username": "dave", "password": "s3cret-pass"},
            content_type="application/json",
        )
        self.assertEqual(token_resp.status_code, 200)
        tokens = token_resp.json()
        self.assertIn("access", tokens)
        self.assertIn("refresh", tokens)

        me_resp = self.client.get(
            reverse("auth-me"),
            HTTP_AUTHORIZATION=f"Bearer {tokens['access']}",
        )
        self.assertEqual(me_resp.status_code, 200)
        self.assertEqual(me_resp.json()["username"], "dave")

    def test_me_requires_authentication(self):
        resp = self.client.get(reverse("auth-me"))
        self.assertEqual(resp.status_code, 401)

    def test_token_refresh(self):
        User.objects.create_user(username="erin", password="s3cret-pass")
        tokens = self.client.post(
            reverse("auth-token"),
            data={"username": "erin", "password": "s3cret-pass"},
            content_type="application/json",
        ).json()
        refresh_resp = self.client.post(
            reverse("auth-token-refresh"),
            data={"refresh": tokens["refresh"]},
            content_type="application/json",
        )
        self.assertEqual(refresh_resp.status_code, 200)
        self.assertIn("access", refresh_resp.json())
