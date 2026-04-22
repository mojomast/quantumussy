"""Wavefunction Analyzer — Superposition of Service States."""

from __future__ import annotations

import math
from typing import Callable, Dict, List

from quantum.models import Eigenstate


def expectation(states: List[Eigenstate], coeffs: List[float],
                accessor: Callable[[Eigenstate], float]) -> float:
    """⟨Ψ|O|Ψ⟩ = Σ |cᵢ|² ⟨φᵢ|O|φᵢ⟩"""
    return sum(c ** 2 * accessor(s) for c, s in zip(coeffs, states))


def uncertainty(states: List[Eigenstate], coeffs: List[float],
                accessor: Callable[[Eigenstate], float]) -> float:
    """ΔO = sqrt(⟨O²⟩ - ⟨O⟩²)"""
    mean = expectation(states, coeffs, accessor)
    mean_sq = sum(c ** 2 * accessor(s) ** 2 for c, s in zip(coeffs, states))
    return math.sqrt(max(0.0, mean_sq - mean ** 2))


def build_wavefunction(service_id: str, states: List[Eigenstate],
                       weights: List[float]) -> Dict:
    """
    Constructs a service wavefunction from observed state weights.
    Weights are normalized to satisfy Σ|cᵢ|² = 1.
    """
    if not states or not weights:
        raise ValueError("states and weights must be non-empty")
    if len(states) != len(weights):
        raise ValueError("states and weights must have the same length")

    total = sum(w ** 2 for w in weights)
    if total == 0:
        raise ValueError("weights must not all be zero")

    coefficients = [w / math.sqrt(total) for w in weights]

    wavefunction: Dict = {
        "service": service_id,
        "psi": [
            {"coefficient": c, "eigenstate": s.name, "probability": c ** 2}
            for c, s in zip(coefficients, states)
        ],
        "uncertainty_latency": uncertainty(states, coefficients, lambda s: s.latency_ms),
        "uncertainty_error": uncertainty(states, coefficients, lambda s: s.error_rate),
        "expected_latency": expectation(states, coefficients, lambda s: s.latency_ms),
        "expected_error_rate": expectation(states, coefficients, lambda s: s.error_rate),
    }

    purity = sum(p["probability"] ** 2 for p in wavefunction["psi"])
    wavefunction["purity"] = purity
    wavefunction["is_pure"] = purity > 0.95

    return wavefunction


def collapse_wavefunction(wavefunction: Dict, measurement: str) -> Dict:
    """
    Measurement collapse: a health check or request forces the service
    into a single eigenstate. Returns the post-measurement state and
    the disturbance (how much the wavefunction changed).
    """
    psi = wavefunction.get("psi", [])
    pre_entropy = -sum(
        p["probability"] * math.log(p["probability"] + 1e-12) for p in psi
    ) if psi else 0.0

    post = {
        "service": wavefunction["service"],
        "measured_state": measurement,
        "pre_measurement_entropy": pre_entropy,
        "post_measurement_entropy": 0.0,
        "disturbance": pre_entropy,
        "recommendation": "reduce_superposition" if pre_entropy > 1.0 else "stable",
    }
    return post
