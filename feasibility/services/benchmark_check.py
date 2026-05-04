from __future__ import annotations

from gaps.models import Gap
from mapping.models import Entity

from feasibility.services.benchmarks_dict import KNOWN_BENCHMARKS
from feasibility.services.common import gap_entities


def assess_benchmark_availability(gap: Gap) -> tuple[float, list[dict]]:
    entities = gap_entities(gap)
    dataset_names = {
        e.name.lower() for e in entities if e.type == Entity.Type.DATASET
    }
    metric_names = {e.name.lower() for e in entities if e.type == Entity.Type.METRIC}

    direct: list[dict] = []
    partial: list[dict] = []
    for benchmark in KNOWN_BENCHMARKS:
        dataset_match = benchmark["dataset"].lower() in dataset_names
        metric_match = benchmark["metric"].lower() in metric_names
        row = {
            "name": benchmark["name"],
            "dataset": benchmark["dataset"],
            "metric": benchmark["metric"],
        }
        if dataset_match and metric_match:
            direct.append(row)
        elif dataset_match or metric_match:
            partial.append(row)

    if direct:
        return 1.0, direct
    if partial:
        return 0.5, partial
    return 0.0, []
