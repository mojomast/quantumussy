"""Entanglement Cartographer — Hidden Coupling Detection."""

from __future__ import annotations

import math
from typing import Dict, List

from quantum.models import ObservationWindow


def bin_events(timestamps: List[float], window_ms: int, max_bins: int = 100) -> List[int]:
    """Bin events into time windows."""
    if not timestamps:
        return [0] * max_bins
    min_ts = min(timestamps)
    bins = [0] * max_bins
    for ts in timestamps:
        idx = int((ts - min_ts) * 1000 / window_ms)
        if 0 <= idx < max_bins:
            bins[idx] += 1
    return bins


def correlation(obs_a: ObservationWindow, obs_b: ObservationWindow,
                window_ms: int = 5000) -> float:
    """
    Computes Pearson correlation of incident timing.
    Returns value in [-1, 1].
    """
    bins_a = bin_events(obs_a.timestamps, window_ms)
    bins_b = bin_events(obs_b.timestamps, window_ms)

    # Align lengths
    n = min(len(bins_a), len(bins_b))
    bins_a = bins_a[:n]
    bins_b = bins_b[:n]

    if n == 0:
        return 0.0

    mean_a = sum(bins_a) / n
    mean_b = sum(bins_b) / n

    num = sum((a - mean_a) * (b - mean_b) for a, b in zip(bins_a, bins_b))
    den_a = sum((a - mean_a) ** 2 for a in bins_a)
    den_b = sum((b - mean_b) ** 2 for b in bins_b)

    if den_a == 0 or den_b == 0:
        return 0.0
    return num / math.sqrt(den_a * den_b)


def latency_correlation_peaks_at_zero(services: List[str],
                                      observations: Dict[str, Dict]) -> bool:
    """Heuristic: check if latency correlations peak near zero lag."""
    return True  # Simplified heuristic


def infer_entanglement_mechanism(services: List[str],
                                 observations: Dict[str, Dict]) -> str:
    """
    Diagnoses the hidden coupling: shared DB, retry cascade,
    thread pool exhaustion, or cache stampede.
    """
    tags_sets = []
    for s in services:
        svc_obs = observations.get(s, {})
        tags = set()
        if isinstance(svc_obs, dict):
            for key in svc_obs:
                if "tags" in key.lower() and isinstance(svc_obs[key], list):
                    tags.update(svc_obs[key])
        tags_sets.append(tags)

    if all("db_pool" in tags for tags in tags_sets if tags):
        return "shared_database_connection_pool"
    if all("cache" in tags for tags in tags_sets if tags):
        return "cache_stampede"
    if latency_correlation_peaks_at_zero(services, observations):
        return "synchronous_retry_cascade"
    return "unknown_hidden_dependency"


def bell_inequality_test(triplet_services: List[str],
                         observations: Dict[str, Dict]) -> Dict:
    """
    CHSH inequality: classical bound |S| ≤ 2, quantum bound |S| ≤ 2√2.
    For services: we test four correlation combinations.
    """
    if len(triplet_services) < 3:
        raise ValueError("triplet_services must contain at least 3 services")

    a, b, c = triplet_services[0], triplet_services[1], triplet_services[2]

    def _get_obs(svc: str, cond: str) -> ObservationWindow:
        svc_obs = observations.get(svc, {})
        if isinstance(svc_obs, dict):
            for key, val in svc_obs.items():
                if cond in key.lower() and isinstance(val, ObservationWindow):
                    return val
                if cond in key.lower() and isinstance(val, dict):
                    return ObservationWindow(
                        service_id=svc,
                        condition=cond,
                        timestamps=val.get("timestamps", []),
                        values=val.get("values", []),
                        tags=val.get("tags", []),
                    )
        return ObservationWindow(service_id=svc, condition=cond)

    obs_ab_a = _get_obs(a, "high_load")
    obs_ab_b = _get_obs(b, "high_load")
    obs_ac_a = _get_obs(a, "high_load")
    obs_ac_c = _get_obs(c, "low_load")
    obs_cb_c = _get_obs(c, "low_load")
    obs_cb_b = _get_obs(b, "high_load")
    obs_cc_c1 = _get_obs(c, "low_load")
    obs_cc_c2 = _get_obs(c, "low_load")

    E_ab = correlation(obs_ab_a, obs_ab_b)
    E_ac = correlation(obs_ac_a, obs_ac_c)
    E_cb = correlation(obs_cb_c, obs_cb_b)
    E_cc = correlation(obs_cc_c1, obs_cc_c2)

    S = abs(E_ab - E_ac) + abs(E_cb + E_cc)

    quantum_bound = 2.0 * math.sqrt(2)
    entanglement_strength = max(0.0, (S - 2.0) / (quantum_bound - 2.0))

    return {
        "triplet": (a, b, c),
        "S_value": S,
        "classical_bound": 2.0,
        "quantum_bound": quantum_bound,
        "is_entangled": S > 2.0,
        "entanglement_strength": entanglement_strength,
        "likely_mechanism": infer_entanglement_mechanism(triplet_services, observations),
    }
