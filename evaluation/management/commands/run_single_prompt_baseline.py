"""Generate single-prompt baseline gaps for a mapping job's corpus.

uv run python manage.py run_single_prompt_baseline 4 --max-gaps 12
"""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from evaluation.single_prompt import generate_single_prompt_gaps
from mapping.models import MappingJob


class Command(BaseCommand):
    help = "Generate single-prompt baseline gaps from a mapping job's corpus."

    def add_arguments(self, parser):
        parser.add_argument("mapping_job_id", type=int)
        parser.add_argument("--max-gaps", type=int, default=12)

    def handle(self, *args, **options):
        try:
            MappingJob.objects.get(pk=options["mapping_job_id"])
        except MappingJob.DoesNotExist as exc:
            raise CommandError(
                f"mapping job {options['mapping_job_id']} not found"
            ) from exc
        job = generate_single_prompt_gaps(
            options["mapping_job_id"], max_gaps=options["max_gaps"]
        )
        self.stdout.write(
            self.style.SUCCESS(
                f"baseline job id={job.id} gaps={job.stats.get('gaps_created')}"
            )
        )
