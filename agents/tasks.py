from __future__ import annotations

from typing import Any

from celery import shared_task

from agents.models import AgentRun
from agents.runner import resume_run, start_run


@shared_task(name="agents.run_graph", bind=True)
def run_graph(
    self,
    run_id: str,
    resume_decision: dict | None = None,
    decided_by_id: int | None = None,
) -> dict[str, Any]:
    """Start or resume an AgentRun's graph. When the graph pauses at a HITL
    node the run is left in awaiting_human_review and the worker returns."""
    run = AgentRun.objects.get(pk=run_id)
    if resume_decision is not None:
        resume_run(run, resume_decision, decided_by_id=decided_by_id)
    else:
        start_run(run)
    return {"run_id": str(run.id), "status": run.status}
