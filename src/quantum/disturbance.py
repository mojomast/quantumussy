"""Measurement Disturbance Tracker — Observer Effect Quantification."""

from __future__ import annotations

import statistics
from typing import Callable, Dict, List

from quantum.models import Service


Sampler = Callable[[], Dict[str, List[float]]]


def sample_quiet(service: Service, duration_ms: int = 30000) -> Dict[str, List[float]]:
    """Sample metrics with minimal external observation.

    In a real implementation this would use internal counters only.
    Here we return empty samples for the baseline.
    """
    return {}


def sample_with_probe(service: Service, probe: Callable,
                      duration_ms: int = 30000) -> Dict[str, List[float]]:
    """Sample metrics while actively running the specified probe.

    In a real implementation this would run the probe and collect metrics.
    Here we return empty samples.
    """
    return {}


def measure_disturbance(
    service: Service,
    observables: Dict[str, List[float]],
    probe_interval_ms: int = 1000,
) -> Dict:
    """
    Quantifies how much observing one metric disturbs another.
    Returns a disturbance matrix: D[i][j] = disturbance to observable j
    caused by measuring observable i.
    """
    observable_names = list(observables.keys())
    if not observable_names:
        return {
            "service": service.name,
            "probe_interval_ms": probe_interval_ms,
            "disturbance_matrix": {},
            "uncertainty_products": [],
            "most_disturbed": 0.0,
            "recommendation": "optimal",
        }

    # Use the provided data as baseline and perturbed samples
    disturbances: Dict[str, Dict[str, float]] = {}
    for obs_name in observable_names:
        row: Dict[str, float] = {}
        baseline = observables[obs_name]
        baseline_mean = statistics.mean(baseline) if baseline else 0.0

        for target_name in observable_names:
            if target_name == obs_name:
                continue
            target = observables[target_name]
            probe_mean = statistics.mean(target) if target else 0.0
            disturbance = abs(probe_mean - baseline_mean) / (abs(baseline_mean) + 1e-9)
            row[target_name] = disturbance

        disturbances[obs_name] = row

    uncertainty_products = []
    for i, obs_i in enumerate(observable_names):
        for j, obs_j in enumerate(observable_names):
            if i >= j:
                continue
            d_ij = disturbances.get(obs_i, {}).get(obs_j, 0.0)
            d_ji = disturbances.get(obs_j, {}).get(obs_i, 0.0)
            product = d_ij * d_ji
            uncertainty_products.append({
                "pair": (obs_i, obs_j),
                "product": product,
                "violates_classical": product > 0.05,
            })

    all_disturbances = [
        d for row in disturbances.values() for d in row.values()
    ]
    most_disturbed = max(all_disturbances) if all_disturbances else 0.0

    recommendation = (
        "increase_probe_interval"
        if any(p["violates_classical"] for p in uncertainty_products)
        else "optimal"
    )

    return {
        "service": service.name,
        "probe_interval_ms": probe_interval_ms,
        "disturbance_matrix": disturbances,
        "uncertainty_products": uncertainty_products,
        "most_disturbed": most_disturbed,
        "recommendation": recommendation,
    }
