"""Score a gap-detection job's gaps with the LLM-as-judge evaluator.

uv run python manage.py judge_job 7
"""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from evaluation.judge import judge_job, judgement_summary
from gaps.models import GapDetectionJob


class Command(BaseCommand):
    help = "Judge a gap-detection job's gaps with the LLM-as-judge evaluator."

    def add_arguments(self, parser):
        parser.add_argument("job_id", type=int)

    def handle(self, *args, **options):
        try:
            GapDetectionJob.objects.get(pk=options["job_id"])
        except GapDetectionJob.DoesNotExist as exc:
            raise CommandError(f"job {options['job_id']} not found") from exc
        result = judge_job(options["job_id"])
        self.stdout.write(
            self.style.SUCCESS(
                f"judged {result['judged']} gap(s) with {result['judge_model']}"
            )
        )
        self.stdout.write(str(judgement_summary(options["job_id"])))
