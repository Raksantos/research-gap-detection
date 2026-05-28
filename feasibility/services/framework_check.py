from __future__ import annotations

from gaps.models import Gap
from mapping.models import Entity
from mapping.services.dictionaries import FRAMEWORKS_BY_METHOD

from feasibility.services.common import gap_entities
from feasibility.services.external_clients import ExternalLookupError, GitHubClient


def assess_framework_availability(
    gap: Gap,
    gh: GitHubClient,
    *,
    force_refresh: bool = False,
) -> tuple[float, list[dict], bool]:
    matched: list[dict] = []
    methods = [
        entity for entity in gap_entities(gap) if entity.type == Entity.Type.METHOD
    ]
    for method in methods:
        for item in FRAMEWORKS_BY_METHOD.get(method.name, []):
            matched.append(
                {
                    "name": item["name"],
                    "url": item.get("url", ""),
                    "source": "dictionary",
                }
            )
    if matched:
        return 1.0, matched, False

    query = " ".join(entity.name for entity in methods).strip()
    if not query:
        query = " ".join(entity.name for entity in gap_entities(gap)).strip()
    if not query:
        return 0.1, [], False

    try:
        repos = gh.search_repos(query, force_refresh=force_refresh)
    except ExternalLookupError:
        return 0.1, [], True
    if repos:
        best_stars = max(int(repo.get("stars") or 0) for repo in repos)
        score = 0.6 if best_stars < 1000 else 0.8
        return score, repos[:10], False
    return 0.1, [], False
