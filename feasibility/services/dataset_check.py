from __future__ import annotations

from gaps.models import Gap
from mapping.models import Entity

from feasibility.services.common import gap_entities, gap_terms
from feasibility.services.external_clients import ExternalLookupError, HuggingFaceClient


def assess_dataset_availability(
    gap: Gap,
    hf: HuggingFaceClient,
    *,
    force_refresh: bool = False,
) -> tuple[float, list[dict], bool]:
    datasets = [
        {
            "name": entity.name,
            "source": "dictionary",
        }
        for entity in gap_entities(gap)
        if entity.type == Entity.Type.DATASET
    ]
    if datasets:
        return 1.0, datasets, False

    query = " ".join(gap_terms(gap)[:4]).strip()
    if not query:
        return 0.2, [], False

    try:
        hits = hf.search_datasets(query, force_refresh=force_refresh)
    except ExternalLookupError:
        return 0.2, [], True
    if hits:
        return 0.7, hits[:10], False
    return 0.2, [], False
