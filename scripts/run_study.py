"""Drive one real end-to-end evaluation for a theme and write a results JSON.

Run via:
    STUDY_THEME="..." STUDY_SLUG="..." STUDY_LIMIT=30 STUDY_MAX_GAPS=10 \
    uv run python manage.py shell -c "exec(open('scripts/run_study.py').read())"

Reproducible glue over already-tested services: ingest -> map -> detect gaps
(+ dedup) -> feasibility -> prioritize -> single-prompt baseline -> LLM-judge ->
evaluate. Writes study_results/<slug>.json.
"""

from __future__ import annotations

import json
import os
import time

from django.contrib.auth import get_user_model

from agents.prioritizer import PrioritizerAgent
from agents.tools_research import run_ingestion
from evaluation.judge import judge_job, judgement_summary
from evaluation.services import evaluate_job
from evaluation.single_prompt import generate_single_prompt_gaps, rank_single_prompt
from feasibility.services.pipeline import run_feasibility_assessment
from gaps.models import GapDetectionJob
from gaps.services.report import build_report
from gaps.tasks import execute_gap_detection_job
from ingestion.models import ProjectDocument
from mapping.models import MappingJob
from mapping.tasks import execute_mapping_job
from projects.models import Project


def _grounding(job_id):
    """Deterministic grounding: fraction of gaps with >=1 corpus evidence quote."""
    from gaps.models import Gap, GapEvidence

    gaps = list(Gap.objects.filter(job_id=job_id))
    n = len(gaps)
    if n == 0:
        return {"n": 0, "grounded_frac": None, "mean_evidence": None}
    counts = [GapEvidence.objects.filter(gap=g).count() for g in gaps]
    grounded = sum(1 for c in counts if c > 0)
    return {
        "n": n,
        "grounded_frac": round(grounded / n, 3),
        "mean_evidence": round(sum(counts) / n, 3),
    }


THEME = os.environ["STUDY_THEME"]
SLUG = os.environ["STUDY_SLUG"]
LIMIT = int(os.environ.get("STUDY_LIMIT", "30"))
MAX_GAPS = int(os.environ.get("STUDY_MAX_GAPS", "10"))
SOURCES = os.environ.get("STUDY_SOURCES", "arxiv,openalex").split(",")
OUTDIR = os.environ.get("STUDY_OUTDIR", "study_results")

os.makedirs(OUTDIR, exist_ok=True)
t0 = time.time()

User = get_user_model()
user, _ = User.objects.get_or_create(
    username="study", defaults={"email": "study@example.com"}
)
project = Project.objects.create(owner=user, name=f"Study: {SLUG}")

ing = run_ingestion(project.id, THEME, sources=SOURCES, limit=LIMIT)
doc_ids = ing["document_ids"]
for did in doc_ids:
    ProjectDocument.objects.get_or_create(project=project, document_id=did)
print(f"[{SLUG}] ingested={ing['persisted']} docs={len(doc_ids)} per_source={ing['per_source_counts']}")

mapping = MappingJob.objects.create(
    project=project,
    status=MappingJob.Status.PENDING,
    document_filter={"document_ids": doc_ids},
)
map_stats = execute_mapping_job(mapping.id)
print(f"[{SLUG}] mapping={map_stats['status']} stats={map_stats['stats']}")

gap_job = GapDetectionJob.objects.create(
    project=project, mapping_job=mapping, status=GapDetectionJob.Status.PENDING
)
gap_stats = execute_gap_detection_job(
    gap_job.id, use_agents=True, use_dedup=True, max_gaps=MAX_GAPS
)
print(f"[{SLUG}] gaps={gap_stats['stats'].get('gaps_created')} deduped={gap_stats['stats'].get('deduped')}")

assessments = run_feasibility_assessment(gap_job.id, max_gaps=MAX_GAPS)
PrioritizerAgent().rank_job(GapDetectionJob.objects.get(pk=gap_job.id))
print(f"[{SLUG}] feasibility_assessed={len(assessments)}")

baseline_job = generate_single_prompt_gaps(mapping.id, max_gaps=MAX_GAPS)
rank_single_prompt(gap_job.id)
print(f"[{SLUG}] baseline_gaps={baseline_job.stats.get('gaps_created')}")

judge_job(gap_job.id)
judge_job(baseline_job.id)
print(f"[{SLUG}] judged system+baseline")

metrics = evaluate_job(GapDetectionJob.objects.get(pk=gap_job.id), persist=True)
report = build_report(GapDetectionJob.objects.get(pk=gap_job.id))

result = {
    "theme": THEME,
    "slug": SLUG,
    "sources": SOURCES,
    "limit": LIMIT,
    "max_gaps": MAX_GAPS,
    "ingested": ing["persisted"],
    "per_source": ing["per_source_counts"],
    "mapping_stats": map_stats["stats"],
    "system_job_id": gap_job.id,
    "baseline_job_id": baseline_job.id,
    "gap_stats": gap_stats["stats"],
    "feasibility_assessed": len(assessments),
    "system_judgement": judgement_summary(gap_job.id),
    "baseline_judgement": judgement_summary(baseline_job.id),
    "system_grounding": _grounding(gap_job.id),
    "baseline_grounding": _grounding(baseline_job.id),
    "metrics": metrics,
    "report_metrics": report["metrics"],
    "confidence_summary": report["confidence_summary"],
    "top_opportunities": report["opportunities"][:5],
    "runtime_seconds": round(time.time() - t0, 1),
}
path = os.path.join(OUTDIR, f"{SLUG}.json")
with open(path, "w") as fh:
    json.dump(result, fh, indent=2, default=str)
print(
    f"STUDY_DONE {path} gaps={gap_stats['stats'].get('gaps_created')} "
    f"baseline={baseline_job.stats.get('gaps_created')} "
    f"runtime={result['runtime_seconds']}s"
)
