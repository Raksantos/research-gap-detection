from __future__ import annotations

import os
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

# Process-global so a graph paused by one request can be resumed by another
# within the same process (dev server). Multi-process prod (separate Celery
# worker) needs a shared store — see the TODO below.
_memory_saver = MemorySaver()


def get_checkpointer() -> Any:
    """Return the LangGraph checkpointer used to persist HITL pauses.

    TODO (B4 cont.): when ``LANGGRAPH_CHECKPOINT_DSN`` is set, return a
    ``PostgresSaver`` (dep ``langgraph-checkpoint-postgres``) so pause/resume
    survives across the web and Celery-worker processes. Until then an
    in-process ``MemorySaver`` is used (works for dev single-process + tests).
    """
    dsn = os.environ.get("LANGGRAPH_CHECKPOINT_DSN")
    if dsn:
        raise NotImplementedError(
            "PostgresSaver wiring is pending (B4 cont.); unset "
            "LANGGRAPH_CHECKPOINT_DSN to use the in-process MemorySaver."
        )
    return _memory_saver
