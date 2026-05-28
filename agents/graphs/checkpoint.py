from __future__ import annotations

import os
import threading
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

# Process-global so a graph paused by one request can be resumed by another
# within the same process (dev server / tests). Multi-process prod (separate
# Celery worker) must set LANGGRAPH_CHECKPOINT_DSN to share state via Postgres.
_memory_saver = MemorySaver()

_pg_lock = threading.Lock()
_pg_saver: Any | None = None


def get_checkpointer() -> Any:
    """Return the LangGraph checkpointer used to persist HITL pauses.

    With ``LANGGRAPH_CHECKPOINT_DSN`` set, returns a process-global
    ``PostgresSaver`` (created and ``setup()`` once) so pause/resume survives
    across the web and Celery-worker processes. Otherwise an in-process
    ``MemorySaver`` (dev single-process + tests).
    """
    dsn = os.environ.get("LANGGRAPH_CHECKPOINT_DSN")
    if not dsn:
        return _memory_saver

    global _pg_saver
    with _pg_lock:
        if _pg_saver is None:
            from langgraph.checkpoint.postgres import PostgresSaver
            from psycopg_pool import ConnectionPool

            # PostgresSaver requires autocommit + dict rows; prepared statements
            # are disabled because pooled connections are reused across threads.
            pool = ConnectionPool(
                dsn,
                kwargs={"autocommit": True, "prepare_threshold": 0},
                open=True,
            )
            saver = PostgresSaver(pool)
            saver.setup()
            _pg_saver = saver
        return _pg_saver
