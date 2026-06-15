"""Lightweight object factories for the evaluation tests.

Builds a gap-detection job with gaps, feasibility assessments, and expert
labels without touching any heavy collaborator (no LLM, no ML model, no HTTP).
"""

from __future__ import annotations

from django.contrib.auth import get_user_model

from evaluation.models import ExpertLabel
from feasibility.models import FeasibilityAssessment
from gaps.models import Gap, GapDetectionJob
from mapping.models import Entity, MappingJob
from projects.models import Project

User = get_user_model()


def make_user(username="evaluator"):
    return User.objects.create_user(username=username, password="x")


def make_job(owner=None):
    owner = owner or make_user("owner")
    project = Project.objects.create(owner=owner, name="P")
    mapping_job = MappingJob.objects.create(
        project=project, status=MappingJob.Status.SUCCESS
    )
    return GapDetectionJob.objects.create(
        project=project,
        mapping_job=mapping_job,
        status=GapDetectionJob.Status.SUCCESS,
    )


def make_entity(name, type_=Entity.Type.METHOD):
    return Entity.objects.create(type=type_, name=name, normalized_name=name.lower())


def make_gap(
    job, *, rarity, support, feasibility=None, type_=Gap.Type.RARE_COMBINATION
):
    gap = Gap.objects.create(
        job=job, type=type_, rarity_score=rarity, support_count=support
    )
    if feasibility is not None:
        FeasibilityAssessment.objects.create(
            gap=gap,
            overall_score=feasibility,
            cost_tier=FeasibilityAssessment.Tier.MED,
            complexity_tier=FeasibilityAssessment.Tier.MED,
            llm_model="test",
        )
    return gap


def label_gap(
    gap, *, relevance, evaluator=None, plausible=True, novel=False, trivial=False
):
    return ExpertLabel.objects.create(
        gap=gap,
        evaluator=evaluator,
        relevance=relevance,
        is_plausible=plausible,
        is_novel=novel,
        is_trivial=trivial,
    )
