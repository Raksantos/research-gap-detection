from __future__ import annotations

from unittest.mock import patch

from django.test import override_settings

from gaps.models import Gap, GapDetectionJob
from gaps.tasks import run_gap_detection_job
from gaps.tests.test_pipeline import FakeOllamaClient, _BaseRarePairFixture


@override_settings(CELERY_TASK_ALWAYS_EAGER=True, CELERY_TASK_EAGER_PROPAGATES=True)
class RunGapDetectionJobTaskTests(_BaseRarePairFixture):
    SUPPORT_DOC_ABSTRACT = "We leave BERT for NER for future work."

    def test_task_runs_pipeline_and_returns_stats(self):
        job = GapDetectionJob.objects.create(
            project=self.mapping_job.project, mapping_job=self.mapping_job
        )
        with patch("gaps.tasks._build_ollama", return_value=FakeOllamaClient()):
            result = run_gap_detection_job.delay(job.id).get()

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["job_id"], job.id)
        self.assertEqual(result["stats"]["gaps_created"], 1)

        job.refresh_from_db()
        self.assertEqual(job.status, GapDetectionJob.Status.SUCCESS)
        self.assertEqual(Gap.objects.filter(job=job).count(), 1)

    def test_task_marks_failed_when_mapping_job_has_no_documents(self):
        from mapping.models import MappingJob

        empty_mapping = MappingJob.objects.create(
            project=self.project,
            status=MappingJob.Status.SUCCESS,
            document_filter={"document_ids": []},
        )
        job = GapDetectionJob.objects.create(
            project=self.project, mapping_job=empty_mapping
        )
        with (
            patch("gaps.tasks._build_ollama", return_value=FakeOllamaClient()),
            self.assertRaises(ValueError),
        ):
            run_gap_detection_job.delay(job.id).get()

        job.refresh_from_db()
        self.assertEqual(job.status, GapDetectionJob.Status.FAILED)
        self.assertIn("no documents", job.error)
