"""Tunneling Pathfinder — Barrier Penetration in Request Routing."""

from __future__ import annotations

import math
from typing import Dict, List, Set, Tuple

from quantum.models import Trace


def tunneling_probability(barrier_height: float, barrier_width: float,
                          request_energy: float) -> float:
    """
    Models the probability of a request bypassing a routing barrier.
    barrier_height = intended routing hops * latency_per_hop
    barrier_width = number of policy checks that should block this path
    request_energy = observed request throughput / baseline throughput
    """
    if request_energy >= barrier_height:
        return 1.0

    kappa = math.sqrt(max(0.0, barrier_height - request_energy))
    exponent = -2.0 * kappa * barrier_width
    return math.exp(exponent)


def shortest_path_length(src: str, dst: str,
                         topology: Dict[str, List[str]]) -> int:
    """BFS shortest path length in the intended topology."""
    if src == dst:
        return 0
    visited: Set[str] = {src}
    queue: List[Tuple[str, int]] = [(src, 0)]
    while queue:
        node, dist = queue.pop(0)
        for neighbor in topology.get(node, []):
            if neighbor == dst:
                return dist + 1
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, dist + 1))
    return 0


def count_policy_checks(src: str, dst: str,
                        topology: Dict[str, List[str]]) -> int:
    """Count policy checks on the shortest path."""
    path_len = shortest_path_length(src, dst, topology)
    return max(1, path_len)


def is_allowed_edge(src: str, dst: str,
                    topology: Dict[str, List[str]]) -> bool:
    """Check if an edge is allowed in the intended topology."""
    return dst in topology.get(src, [])


def classify_tunnel(src: str, dst: str, trace: Trace) -> str:
    """Classify the physical mechanism of the tunneling event."""
    tags_lower = [t.lower() for t in trace.tags]
    if "cdn" in tags_lower:
        return "cdn_edge_rewrite"
    if "cache" in tags_lower:
        return "cache_hit_bypass"
    if "stale_route_table" in tags_lower:
        return "stale_service_mesh_route"
    if "direct_db" in tags_lower:
        return "direct_database_connection"
    return "unknown_barrier_penetration"


def find_tunneling_paths(trace_log: List[Trace],
                         intended_topology: Dict[str, List[str]]) -> List[Dict]:
    """
    Scans distributed traces for paths that violate the intended topology.
    Each violation is a "tunneling event."
    """
    tunnels: List[Dict] = []
    for trace in trace_log:
        path = [span.service for span in trace.spans]

        for i in range(len(path) - 1):
            src, dst = path[i], path[i + 1]

            if not is_allowed_edge(src, dst, intended_topology):
                barrier_height = shortest_path_length(src, dst, intended_topology)
                barrier_width = count_policy_checks(src, dst, intended_topology)
                request_energy = trace.throughput_ratio

                prob = tunneling_probability(barrier_height, barrier_width, request_energy)

                tunnels.append({
                    "trace_id": trace.id,
                    "tunnel": (src, dst),
                    "barrier_height": barrier_height,
                    "barrier_width": barrier_width,
                    "request_energy": request_energy,
                    "tunneling_probability": prob,
                    "mechanism": classify_tunnel(src, dst, trace),
                    "severity": "critical" if prob > 0.5 else "warning",
                })

    return tunnels
