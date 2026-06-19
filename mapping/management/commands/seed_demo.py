"""Seed a self-contained demo dataset for local development and e2e testing.

Creates a demo user, a project, a small corpus, a completed mapping job (clusters,
entities, co-occurrences), detected gaps with evidence, feasibility assessments
(including the attackable verdict), and a finished end-to-end agent run whose
stats surface all four agents. Re-running replaces the demo project's data.
"""

from __future__ import annotations

from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand
from django.utils import timezone


class Command(BaseCommand):
    help = "Seed a demo user, project, corpus, mapping, gaps, feasibility, and a run."

    def add_arguments(self, parser):
        parser.add_argument("--username", default="demo")
        parser.add_argument("--password", default="demo12345")

    def handle(self, *args, **options):
        from agents.models import AgentRun
        from feasibility.models import FeasibilityAssessment
        from gaps.models import Gap, GapDetectionJob, GapEvidence
        from ingestion.models import Document, ProjectDocument
        from mapping.models import (
            Cluster,
            CoOccurrence,
            DocumentEntity,
            Entity,
            MappingJob,
        )
        from projects.models import Project

        now = timezone.now()
        user_model = get_user_model()
        user, _ = user_model.objects.get_or_create(
            username=options["username"],
            defaults={"email": "demo@example.com"},
        )
        user.set_password(options["password"])
        user.save()

        Project.objects.filter(owner=user, name="Demo Project").delete()
        project = Project.objects.create(
            owner=user,
            name="Demo Project",
            description="Seeded demo corpus for local development and e2e tests.",
        )

        samples = [
            (
                "Reinforcement learning for robotic manipulation",
                "We train manipulation policies with PPO. Future work: sample "
                "efficiency remains an open problem for real-world robots.",
            ),
            (
                "Offline reinforcement learning with conservative value estimates",
                "We study offline RL. A limitation is the lack of standardized "
                "benchmarks for safety-critical control.",
            ),
            (
                "Graph neural networks for molecular property prediction",
                "We apply graph neural networks with message passing. Future "
                "research could explore reinforcement learning for search.",
            ),
            (
                "Message passing networks for combinatorial optimization",
                "Graph neural networks solve routing. It remains unclear how to "
                "scale message passing to very large graphs.",
            ),
        ]
        docs = []
        for i, (title, abstract) in enumerate(samples):
            doc, _ = Document.objects.get_or_create(
                source="arxiv",
                external_id=f"demo-{i}",
                defaults={
                    "title": title,
                    "abstract": abstract,
                    "year": 2024,
                    "citation_count": 12 + i,
                },
            )
            ProjectDocument.objects.get_or_create(project=project, document=doc)
            docs.append(doc)

        mapping = MappingJob.objects.create(
            project=project,
            status=MappingJob.Status.SUCCESS,
            document_filter={"document_ids": [d.id for d in docs]},
            stats={
                "clusters": 2,
                "clustered_documents": len(docs),
                "noise_documents": 0,
            },
            finished_at=now,
        )
        Cluster.objects.create(
            job=mapping,
            label="Reinforcement Learning",
            keywords=["reinforcement learning", "policy", "reward"],
            size=2,
        )
        Cluster.objects.create(
            job=mapping,
            label="Graph Neural Networks",
            keywords=["graph neural network", "message passing"],
            size=2,
        )

        rl = Entity.objects.get_or_create(
            type=Entity.Type.METHOD,
            normalized_name="reinforcement learning",
            defaults={"name": "Reinforcement Learning"},
        )[0]
        ppo = Entity.objects.get_or_create(
            type=Entity.Type.METHOD,
            normalized_name="ppo",
            defaults={"name": "PPO"},
        )[0]
        gnn = Entity.objects.get_or_create(
            type=Entity.Type.METHOD,
            normalized_name="graph neural network",
            defaults={"name": "Graph Neural Network"},
        )[0]
        for doc in docs[:2]:
            DocumentEntity.objects.get_or_create(document=doc, entity=rl)
            DocumentEntity.objects.get_or_create(document=doc, entity=ppo)
        for doc in docs[2:]:
            DocumentEntity.objects.get_or_create(document=doc, entity=gnn)
        DocumentEntity.objects.get_or_create(document=docs[2], entity=rl)

        for left, right, weight in ((rl, ppo, 2), (rl, gnn, 1)):
            a, b = sorted((left.id, right.id))
            CoOccurrence.objects.get_or_create(
                job=mapping, entity_a_id=a, entity_b_id=b, defaults={"weight": weight}
            )

        agent_stats = {
            "writer_calls": 2,
            "reviewer_calls": 2,
            "reviewer_rewrites": 1,
            "reasoning_samples": [
                ["Identified the entity pair", "Checked grounding in evidence"]
            ],
        }
        gap_job = GapDetectionJob.objects.create(
            project=project,
            mapping_job=mapping,
            status=GapDetectionJob.Status.SUCCESS,
            stats={"documents": len(docs), "gaps_created": 2, "agents": agent_stats},
            llm_model="demo-model",
            llm_base_url="http://demo",
            finished_at=now,
        )

        gap_rl_gnn = Gap.objects.create(
            job=gap_job,
            type=Gap.Type.FUTURE_WORK,
            entity_a=rl,
            entity_b=gnn,
            rarity_score=0.86,
            support_count=2,
            mean_citations=12.0,
            summary="Combining reinforcement learning with graph neural networks "
            "for combinatorial search is underexplored.",
            rationale="Both areas are active but their intersection has little "
            "supporting work in the corpus, and authors flag it as future work.",
            priority_rank=1,
        )
        GapEvidence.objects.create(
            gap=gap_rl_gnn,
            document=docs[2],
            phrase_type=GapEvidence.PhraseType.FUTURE_WORK,
            quote="Future research could explore reinforcement learning for search.",
            llm_confidence=0.9,
        )
        gap_rl_ppo = Gap.objects.create(
            job=gap_job,
            type=Gap.Type.LIMITATION,
            entity_a=rl,
            entity_b=ppo,
            rarity_score=0.42,
            support_count=2,
            mean_citations=12.5,
            summary="Standardized safety benchmarks for offline RL with PPO are missing.",
            rationale="A limitation noted across the corpus is the absence of "
            "shared safety-critical benchmarks.",
            priority_rank=2,
        )
        GapEvidence.objects.create(
            gap=gap_rl_ppo,
            document=docs[1],
            phrase_type=GapEvidence.PhraseType.LIMITATION,
            quote="A limitation is the lack of standardized benchmarks.",
            llm_confidence=0.8,
        )

        FeasibilityAssessment.objects.create(
            gap=gap_rl_gnn,
            dataset_score=1.0,
            benchmark_score=0.5,
            framework_score=1.0,
            cost_score=1.0,
            complexity_score=0.5,
            maturity_score=1.0,
            overall_score=0.83,
            cost_tier="low",
            complexity_tier="med",
            maturity_tier="low",
            matched_datasets=[{"name": "D4RL"}],
            matched_benchmarks=[],
            matched_frameworks=[{"name": "Stable-Baselines3"}],
            justification="Datasets and an open-source framework exist; complexity "
            "is moderate, so the gap is feasible to attack.",
            is_attackable=True,
            attackable_reasoning="Overall feasibility clears the threshold, a dataset "
            "and framework are available, and complexity is not high.",
            area_constraints={
                "methods": ["Reinforcement Learning", "Graph Neural Network"]
            },
            llm_model="demo-model",
        )
        FeasibilityAssessment.objects.create(
            gap=gap_rl_ppo,
            dataset_score=0.3,
            benchmark_score=0.0,
            framework_score=1.0,
            cost_score=0.5,
            complexity_score=0.1,
            maturity_score=0.5,
            overall_score=0.4,
            cost_tier="med",
            complexity_tier="high",
            maturity_tier="med",
            matched_datasets=[],
            matched_benchmarks=[],
            matched_frameworks=[{"name": "Stable-Baselines3"}],
            justification="No standardized benchmark exists and complexity is high.",
            is_attackable=False,
            attackable_reasoning="No dataset or benchmark is available and the "
            "estimated complexity is high, so the gap is not yet attackable.",
            area_constraints={"methods": ["Reinforcement Learning", "PPO"]},
            llm_model="demo-model",
        )

        AgentRun.objects.create(
            graph=AgentRun.Graph.END_TO_END,
            status=AgentRun.Status.SUCCESS,
            owner=user,
            project=project,
            config={
                "theme": "reinforcement learning for robotics",
                "hitl": {"gap_approval": False},
            },
            stats={
                "query_generation": {
                    "theme": "reinforcement learning for robotics",
                    "query": "reinforcement learning robotic manipulation",
                    "sources": ["arxiv", "openalex"],
                },
                "ingestion": {"persisted": len(docs)},
                "mapping": {"clusters": 2},
                "gap_detection": {
                    "job_id": gap_job.id,
                    "status": "success",
                    "stats": {"gaps_created": 2, "agents": agent_stats},
                },
                "feasibility": {
                    "gap_detection_job_id": gap_job.id,
                    "assessed_count": 2,
                },
                "prioritize": {"gap_detection_job_id": gap_job.id, "ranked": 2},
                "explanation": {"top_gap_ids": [gap_rl_gnn.id, gap_rl_ppo.id]},
            },
            related_job_id=gap_job.id,
            mapping_job_id=mapping.id,
            gap_detection_job_id=gap_job.id,
            finished_at=now,
        )

        self.stdout.write(
            self.style.SUCCESS(
                f"Seeded project '{project.name}' (id={project.id}) for user "
                f"'{user.username}' with {len(docs)} docs, 2 gaps, and 1 agent run."
            )
        )
