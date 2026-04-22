"""Decoherence Monitor — Environmental Noise & State Decay."""

from __future__ import annotations

import math
from typing import Dict, List

from quantum.utils import approximate_eigenvalues


def build_density_matrix(node_states: Dict[str, Dict[str, float]]) -> List[List[float]]:
    """
    Constructs a density matrix from node states.
    ρ[i][j] = overlap between node i's state and node j's state.
    Diagonal = local purity. Off-diagonal = coherence.
    """
    nodes = list(node_states.keys())
    n = len(nodes)

    vectors: Dict[str, List[float]] = {}
    for node in nodes:
        vals = list(node_states[node].values())
        norm = math.sqrt(sum(v ** 2 for v in vals))
        vectors[node] = [v / norm for v in vals] if norm > 0 else vals

    if not nodes:
        return []

    dim = len(vectors[nodes[0]])
    rho = [[0.0] * dim for _ in range(dim)]

    for node in nodes:
        v = vectors[node]
        for i in range(dim):
            for j in range(dim):
                vi = v[i] if i < len(v) else 0.0
                vj = v[j] if j < len(v) else 0.0
                rho[i][j] += vi * vj / n

    return rho


def partition_event_detected(rho_history: List[List[List[float]]]) -> bool:
    """Heuristic: detect sudden drop in off-diagonal elements."""
    if len(rho_history) < 2:
        return False
    off = []
    for rho in rho_history[-2:]:
        dim = len(rho)
        if dim <= 1:
            off.append(0.0)
            continue
        val = sum(abs(rho[i][j]) for i in range(dim) for j in range(dim) if i != j)
        off.append(val / (dim * (dim - 1)))
    if len(off) == 2:
        return off[1] < off[0] * 0.5
    return False


def clock_skew_detected(rho_history: List[List[List[float]]]) -> bool:
    """Heuristic: gradual decay suggests clock skew."""
    if len(rho_history) < 3:
        return False
    off = []
    for rho in rho_history:
        dim = len(rho)
        if dim <= 1:
            off.append(0.0)
            continue
        val = sum(abs(rho[i][j]) for i in range(dim) for j in range(dim) if i != j)
        off.append(val / (dim * (dim - 1)))
    # Monotonic decrease
    return all(off[i] >= off[i + 1] for i in range(len(off) - 1))


def gc_pause_detected(rho_history: List[List[List[float]]]) -> bool:
    """Heuristic: sudden partial drop suggests GC pause."""
    if len(rho_history) < 2:
        return False
    off = []
    for rho in rho_history[-2:]:
        dim = len(rho)
        if dim <= 1:
            off.append(0.0)
            continue
        val = sum(abs(rho[i][j]) for i in range(dim) for j in range(dim) if i != j)
        off.append(val / (dim * (dim - 1)))
    if len(off) == 2:
        drop = off[0] - off[1]
        return 0.1 * off[0] < drop < 0.4 * off[0]
    return False


def diagnose_decoherence_sources(rho_history: List[List[List[float]]]) -> List[str]:
    """
    Maps drops in coherence to environmental events:
    network partition, clock skew, GC pause, retry storm.
    """
    causes: List[str] = []
    if partition_event_detected(rho_history):
        causes.append("network_partition")
    if clock_skew_detected(rho_history):
        causes.append("clock_skew")
    if gc_pause_detected(rho_history):
        causes.append("garbage_collection_pause")
    return causes


def decoherence_rate(rho_history: List[List[List[float]]],
                     dt_ms: float) -> Dict:
    """
    Fits the exponential decay of off-diagonal elements.
    ρ_off(t) = ρ_off(0) * exp(-t / T₂)
    """
    off_diagonal_magnitudes: List[float] = []
    for rho in rho_history:
        dim = len(rho)
        if dim <= 1:
            off_diagonal_magnitudes.append(0.0)
            continue
        off = sum(abs(rho[i][j]) for i in range(dim) for j in range(dim) if i != j)
        off_diagonal_magnitudes.append(off / (dim * (dim - 1)))

    if len(off_diagonal_magnitudes) >= 2 and off_diagonal_magnitudes[0] > 0:
        r0, r1 = off_diagonal_magnitudes[0], off_diagonal_magnitudes[1]
        if r1 < r0:
            T2 = -dt_ms / math.log(r1 / r0)
        else:
            T2 = float("inf")
    else:
        T2 = float("inf")

    eigenvalues = approximate_eigenvalues(rho_history[-1]) if rho_history else []
    entropy = max(0.0, -sum(l * math.log(l + 1e-12) for l in eigenvalues if l > 0))
    max_entropy = math.log(len(eigenvalues)) if eigenvalues else 0.0

    current_coherence = off_diagonal_magnitudes[-1] if off_diagonal_magnitudes else 0.0

    if T2 > 1000:
        state = "coherent"
    elif T2 > 100:
        state = "decohering"
    else:
        state = "classical_mixture"

    return {
        "T2_ms": T2,
        "current_coherence": current_coherence,
        "von_neumann_entropy": entropy,
        "max_entropy": max_entropy,
        "state": state,
        "causes": diagnose_decoherence_sources(rho_history),
    }
