from __future__ import annotations

from typing import Annotated, TypedDict


def _merge(left: dict, right: dict) -> dict:
    return {**left, **right}


class OrchestrationState(TypedDict, total=False):
    """Shared state threaded through the orchestration graphs.

    Stages reuse existing job rows when an id is supplied, otherwise they
    create one for `project_id` and write the new id back into the state so
    downstream stages can chain off it. Each stage writes its summary into
    `stats` under its stage name; `stats` uses a merge reducer so each node
    contributes without clobbering earlier stages.
    """

    # Owning project; required so mapping/gap stages can self-create their job.
    project_id: int | None
    # Query-driven ingestion (end_to_end only); when set, the run ingests first
    # and scopes the map to the resulting documents.
    query: str | None
    sources: list[str] | None
    limit: int | None
    ingested_document_ids: list[int] | None
    mapping_job_id: int | None
    gap_detection_job_id: int | None
    max_gaps: int | None
    # HITL toggles, e.g. {"gap_approval": True}. Default gap_approval is on.
    hitl: dict
    # Human decision captured at the gap_approval pause (ids to keep).
    approved_gap_ids: list[int] | None
    stats: Annotated[dict, _merge]
