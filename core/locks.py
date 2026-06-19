"""Best-effort project-scoped locking for heavy pipeline stages.

A project lock keeps a standalone mapping/gap/feasibility job from running the
heavy stages at the same time as an autonomous agent run on the same project.
The lock is best-effort: when Redis is unavailable (single-process dev or tests)
it degrades to a no-op so callers always proceed.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator

log = logging.getLogger(__name__)

DEFAULT_LOCK_TIMEOUT_SECONDS = 1800


@contextlib.contextmanager
def project_lock(
    project_id: int | None, *, timeout: int = DEFAULT_LOCK_TIMEOUT_SECONDS
) -> Iterator[bool]:
    """Acquire a best-effort Redis lock for a project's heavy stages.

    Args:
        project_id: The project to lock; ``None`` disables locking.
        timeout: Lock auto-expiry in seconds, so a crashed holder cannot wedge
            the project permanently.

    Yields:
        ``True`` when the lock was acquired (or locking is unavailable and the
        caller should proceed), ``False`` when another holder owns the lock.

    Notes:
        Acquisition is non-blocking; callers decide whether to defer. Any Redis
        error degrades to a no-op that yields ``True``.
    """
    if project_id is None:
        yield True
        return

    lock = None
    acquired = True
    try:
        import redis
        from django.conf import settings

        client = redis.Redis.from_url(
            getattr(settings, "CELERY_BROKER_URL", "redis://localhost:6379/0")
        )
        lock = client.lock(
            f"rgd:project-lock:{project_id}", timeout=timeout, blocking_timeout=0
        )
        acquired = bool(lock.acquire(blocking=False))
    except Exception:
        log.debug("project_lock unavailable for project=%s; proceeding", project_id)
        lock = None
        acquired = True

    try:
        yield acquired
    finally:
        if lock is not None and acquired:
            with contextlib.suppress(Exception):
                lock.release()
