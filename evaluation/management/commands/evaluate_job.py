"""Run the evaluation harness for a gap-detection job and print a metrics table.

    uv run python manage.py evaluate_job 7
    uv run python manage.py evaluate_job 7 --k 5 10 --no-persist
"""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from evaluation.services import evaluate_job
from gaps.models import GapDetectionJob


def _fmt(value) -> str:
    if value is None:
        return "  -  "
    return f"{value:6.3f}"


class Command(BaseCommand):
    help = "Evaluate ranking strategies for a gap-detection job."

    def add_arguments(self, parser):
        parser.add_argument("job_id", type=int)
        parser.add_argument("--k", type=int, nargs="+", default=[5, 10])
        parser.add_argument("--min-relevance", type=float, default=4.0)
        parser.add_argument("--no-persist", action="store_true")

    def handle(self, *args, **options):
        try:
            job = GapDetectionJob.objects.get(pk=options["job_id"])
        except GapDetectionJob.DoesNotExist as exc:
            raise CommandError(f"job {options['job_id']} not found") from exc

        result = evaluate_job(
            job,
            k_values=options["k"],
            min_relevance=options["min_relevance"],
            persist=not options["no_persist"],
        )

        cov = result["coverage"]
        self.stdout.write(
            f"job={job.id}  gaps={cov['total_gaps']}  "
            f"labeled={cov['labeled_gaps']}  relevant={cov['relevant_gaps']}  "
            f"evaluators={cov['evaluators']}"
        )

        self.stdout.write("\nDivergence from full system (no labels needed):")
        self.stdout.write(f"  {'strategy':<20}{'spearman':>10}{'kendall':>10}")
        for name, d in result["descriptive"].items():
            self.stdout.write(
                f"  {name:<20}{_fmt(d['spearman_vs_full']):>10}"
                f"{_fmt(d['kendall_vs_full']):>10}"
            )

        if result["quality"]:
            self.stdout.write("\nQuality vs expert labels:")
            self.stdout.write(
                f"  {'strategy':<20}{'spearman':>10}{'kendall':>10}{'MAP':>10}"
            )
            for name, q in result["quality"].items():
                self.stdout.write(
                    f"  {name:<20}{_fmt(q['spearman']):>10}"
                    f"{_fmt(q['kendall']):>10}{_fmt(q['map']):>10}"
                )
        else:
            self.stdout.write(f"\n{result['quality_note']}")

        if result.get("deferred_strategies"):
            deferred = ", ".join(result["deferred_strategies"])
            self.stdout.write(f"\ndeferred strategies: {deferred}")

        if "evaluation_run_id" in result:
            self.stdout.write(
                self.style.SUCCESS(
                    f"\npersisted EvaluationRun id={result['evaluation_run_id']}"
                )
            )
