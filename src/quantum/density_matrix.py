"""Density Matrix Synthesizer — Holistic Quantum State Reconstruction."""

from __future__ import annotations

import math
from typing import Dict, List, Optional

from quantum.models import Service
from quantum.utils import approximate_eigenvalues


def service_index(svc_id: str, services: List[Service]) -> Optional[int]:
    for idx, svc in enumerate(services):
        if svc.id == svc_id:
            return idx
    return None


def quantum_mutual_information(rho: List[List[float]], i: int, j: int) -> float:
    """
    I(A:B) for subsystems i and j.
    Approximated by correlation of their reduced density matrices.
    """
    bi, bj = 2 * i, 2 * j
    dim = len(rho)
    sub = [
        [rho[bi][bj] if bi < dim and bj < dim else 0.0,
         rho[bi][bj + 1] if bi < dim and bj + 1 < dim else 0.0],
        [rho[bi + 1][bj] if bi + 1 < dim and bj < dim else 0.0,
         rho[bi + 1][bj + 1] if bi + 1 < dim and bj + 1 < dim else 0.0],
    ]
    ev = approximate_eigenvalues(sub)
    s_ab = -sum(l * math.log(l + 1e-12) for l in ev if l > 0)

    ev_a = approximate_eigenvalues([
        [rho[bi][bi] if bi < dim else 0.0, 0.0],
        [0.0, rho[bi + 1][bi + 1] if bi + 1 < dim else 0.0],
    ])
    ev_b = approximate_eigenvalues([
        [rho[bj][bj] if bj < dim else 0.0, 0.0],
        [0.0, rho[bj + 1][bj + 1] if bj + 1 < dim else 0.0],
    ])
    s_a = -sum(l * math.log(l + 1e-12) for l in ev_a if l > 0)
    s_b = -sum(l * math.log(l + 1e-12) for l in ev_b if l > 0)

    return max(0.0, s_a + s_b - s_ab)


def classify_mesh_state(purity: float, entropy: float, tunnel_count: int) -> str:
    """Classifies the overall quantum character of the mesh."""
    if purity > 0.9 and tunnel_count == 0:
        return "quantum_pure_state"
    if purity > 0.5:
        return "quantum_mixed_state"
    if entropy > math.log(4):
        return "classical_mixture"
    return "decohering_superposition"


def synthesize_mesh_density_matrix(
    services: List[Service],
    wavefunctions: Dict[str, Dict],
    entanglements: List[Dict],
    disturbances: Dict[str, Dict],
    tunnels: List[Dict],
    decoherence: Dict,
) -> Dict:
    """
    Constructs the composite density matrix of the entire mesh.
    Each service is a subsystem; the full matrix is the tensor product
    approximated by a block-structured matrix.
    """
    n = len(services)
    dim = 2 * n

    rho = [[0.0] * dim for _ in range(dim)]

    # Diagonal blocks: local superposition (from Wavefunction Analyzer)
    for i, svc in enumerate(services):
        wf = wavefunctions.get(svc.id, {})
        base = 2 * i
        if "purity" in wf:
            p = wf["purity"]
            rho[base][base] = p
            rho[base + 1][base + 1] = 1.0 - p
        else:
            rho[base][base] = 0.5
            rho[base + 1][base + 1] = 0.5

    # Off-diagonal blocks: entanglement (from Entanglement Cartographer)
    for ent in entanglements:
        triplet = ent.get("triplet", ())
        if len(triplet) < 2:
            continue
        a, b = triplet[0], triplet[1]
        i = service_index(a, services)
        j = service_index(b, services)
        if i is not None and j is not None:
            strength = ent.get("entanglement_strength", 0.0)
            rho[2 * i][2 * j] = strength
            rho[2 * j][2 * i] = strength

    # Normalize trace to 1
    trace = sum(rho[i][i] for i in range(dim))
    if trace > 0:
        for i in range(dim):
            for j in range(dim):
                rho[i][j] /= trace

    eigenvalues = approximate_eigenvalues(rho)
    entropy = -sum(l * math.log(l + 1e-12) for l in eigenvalues if l > 0)
    purity = sum(l ** 2 for l in eigenvalues)

    mutual_informations = []
    for i in range(n):
        for j in range(i + 1, n):
            mi = quantum_mutual_information(rho, i, j)
            mutual_informations.append({
                "pair": (services[i].id, services[j].id),
                "mutual_information": mi,
            })

    max_mi = max(
        (m["mutual_information"] for m in mutual_informations),
        default=0.0,
    )
    is_separable = purity > 0.8 and max_mi < 0.1

    top_entangled_pairs = sorted(
        mutual_informations, key=lambda x: x["mutual_information"], reverse=True
    )[:5]

    decoherence_contribution = decoherence.get("von_neumann_entropy", 0.0) / (entropy + 1e-12)
    tunneling_contribution = len(tunnels) / (n + 1e-9)

    mesh_quantum_state = classify_mesh_state(purity, entropy, len(tunnels))

    return {
        "dimension": dim,
        "density_matrix": rho,
        "eigenvalues": eigenvalues,
        "von_neumann_entropy": entropy,
        "max_entropy": math.log(dim) if dim > 0 else 0.0,
        "purity": purity,
        "is_pure": purity > 0.95,
        "is_separable": is_separable,
        "top_entangled_pairs": top_entangled_pairs,
        "decoherence_contribution": decoherence_contribution,
        "tunneling_contribution": tunneling_contribution,
        "mesh_quantum_state": mesh_quantum_state,
    }
