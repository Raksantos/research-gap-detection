from __future__ import annotations

from typing import Annotated, TypedDict


def _merge(left: dict, right: dict) -> dict:
    return {**left, **right}


class OrchestrationState(TypedDict, total=False):
    """Shared state threaded through the orchestration graphs.

    Stages reference existing job rows by id (created by the caller) and write
    their summaries into `stats` under their stage name. `stats` uses a merge
    reducer so each node contributes without clobbering earlier stages.
    """

    mapping_job_id: int | None
    gap_detection_job_id: int | None
    max_gaps: int | None
    # HITL toggles, e.g. {"gap_approval": True}. Default gap_approval is on.
    hitl: dict
    # Human decision captured at the gap_approval pause (ids to keep).
    approved_gap_ids: list[int] | None
    stats: Annotated[dict, _merge]
