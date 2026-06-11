from rest_framework.test import APITestCase

from evaluation.models import ExpertLabel

from ._factories import make_gap, make_job, make_user


class EvaluationViewTests(APITestCase):
    def setUp(self):
        self.user = make_user("owner")
        self.client.force_authenticate(self.user)
        self.job = make_job(owner=self.user)
        self.g1 = make_gap(self.job, rarity=0.9, support=5, feasibility=0.9)
        self.g2 = make_gap(self.job, rarity=0.2, support=1, feasibility=0.2)

        # A job owned by someone else, for scoping checks.
        self.other = make_job(owner=make_user("intruder"))
        self.other_gap = make_gap(self.other, rarity=0.5, support=2, feasibility=0.5)

    def test_run_evaluation(self):
        resp = self.client.post(
            "/api/evaluation/run/", {"gap_detection_job_id": self.job.id}, format="json"
        )
        self.assertEqual(resp.status_code, 201)
        self.assertEqual(resp.data["coverage"]["total_gaps"], 2)
        self.assertIn("evaluation_run_id", resp.data)

    def test_run_evaluation_foreign_job_404(self):
        resp = self.client.post(
            "/api/evaluation/run/",
            {"gap_detection_job_id": self.other.id},
            format="json",
        )
        self.assertEqual(resp.status_code, 404)

    def test_upsert_labels(self):
        body = {
            "labels": [
                {"gap_id": self.g1.id, "relevance": 5, "is_plausible": True},
                {"gap_id": self.g2.id, "relevance": 2, "is_trivial": True},
            ]
        }
        resp = self.client.post("/api/evaluation/labels/", body, format="json")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["total"], 2)
        self.assertEqual(ExpertLabel.objects.count(), 2)

        # Re-labeling the same gap overwrites, not duplicates.
        resp = self.client.post(
            "/api/evaluation/labels/",
            {"labels": [{"gap_id": self.g1.id, "relevance": 3}]},
            format="json",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(ExpertLabel.objects.filter(gap=self.g1).count(), 1)
        self.assertEqual(ExpertLabel.objects.get(gap=self.g1).relevance, 3)

    def test_label_foreign_gap_404(self):
        resp = self.client.post(
            "/api/evaluation/labels/",
            {"labels": [{"gap_id": self.other_gap.id, "relevance": 5}]},
            format="json",
        )
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(ExpertLabel.objects.count(), 0)

    def test_list_runs_and_detail(self):
        self.client.post(
            "/api/evaluation/run/", {"gap_detection_job_id": self.job.id}, format="json"
        )
        resp = self.client.get(
            f"/api/evaluation/runs/?gap_detection_job_id={self.job.id}"
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["total"], 1)
        run_id = resp.data["runs"][0]["id"]

        detail = self.client.get(f"/api/evaluation/runs/{run_id}/")
        self.assertEqual(detail.status_code, 200)
        # Same top-level shape as POST /run/ (the metrics table, not nested).
        self.assertIn("descriptive", detail.data)
        self.assertEqual(detail.data["id"], run_id)

    def test_list_labels(self):
        self.client.post(
            "/api/evaluation/labels/",
            {"labels": [{"gap_id": self.g1.id, "relevance": 4}]},
            format="json",
        )
        resp = self.client.get(
            f"/api/evaluation/labels/?gap_detection_job_id={self.job.id}"
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data["total"], 1)
        self.assertEqual(resp.data["labels"][0]["relevance"], 4)
