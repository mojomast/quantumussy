"""CLI interface for Quantum."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from quantum import __version__
from quantum.db import QuantumDatabase
from quantum.models import Eigenstate, NodeState, ObservationWindow, Service, Span, Trace
from quantum.wavefunction import build_wavefunction, collapse_wavefunction
from quantum.entanglement import bell_inequality_test
from quantum.disturbance import measure_disturbance
from quantum.tunneling import find_tunneling_paths
from quantum.decoherence import build_density_matrix, decoherence_rate
from quantum.density_matrix import synthesize_mesh_density_matrix


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _output(data: Any, args: argparse.Namespace) -> None:
    if args.format == "json":
        print(json.dumps(data, indent=2, default=str))
    else:
        _print_human(data, args.command)


def _print_human(data: Any, command: str) -> None:
    if isinstance(data, dict):
        for key, val in data.items():
            if isinstance(val, float):
                print(f"{key}: {val:.6f}")
            elif isinstance(val, list) and val and isinstance(val[0], dict):
                print(f"{key}:")
                for item in val:
                    print(f"  - {item}")
            else:
                print(f"{key}: {val}")
    elif isinstance(data, list):
        for item in data:
            print(item)
    else:
        print(data)


def cmd_superposition(args: argparse.Namespace) -> int:
    """Analyze service state superposition."""
    db = QuantumDatabase()
    states = [
        Eigenstate(name="stable", latency_ms=50.0, error_rate=0.01, throughput_rps=1000.0),
        Eigenstate(name="canary", latency_ms=120.0, error_rate=0.05, throughput_rps=200.0),
        Eigenstate(name="degraded", latency_ms=300.0, error_rate=0.20, throughput_rps=50.0),
    ]
    weights = [0.7, 0.2, 0.1]
    wf = build_wavefunction(args.service, states, weights)
    wf["created_at"] = _now()
    db.insert_wavefunction(wf)
    _output(wf, args)
    return 0


def cmd_entangle(args: argparse.Namespace) -> int:
    """Run Bell inequality test on service triplet."""
    db = QuantumDatabase()
    triplet = [s.strip() for s in args.triplet.split(",")]
    if len(triplet) < 3:
        print("Error: triplet must contain 3 comma-separated service IDs", file=sys.stderr)
        return 1

    observations: Dict[str, Dict] = {}
    for svc in triplet:
        observations[svc] = {
            "high_load": ObservationWindow(
                service_id=svc,
                condition="high_load",
                timestamps=[float(i * 1000) for i in range(20)],
                values=[10.0 + i for i in range(20)],
            ),
            "low_load": ObservationWindow(
                service_id=svc,
                condition="low_load",
                timestamps=[float(i * 1000) for i in range(20)],
                values=[5.0 + i * 0.5 for i in range(20)],
            ),
        }

    result = bell_inequality_test(triplet, observations)
    result["created_at"] = _now()
    db.insert_entanglement(result)
    _output(result, args)
    return 0


def cmd_measure(args: argparse.Namespace) -> int:
    """Quantify observer disturbance."""
    db = QuantumDatabase()
    service = Service(id=args.service, name=args.service)
    observables: Dict[str, List[float]] = {
        "cpu_percent": [10.0, 12.0, 11.0, 13.0, 10.5],
        "memory_mbytes": [256.0, 260.0, 258.0, 265.0, 255.0],
        "latency_ms": [50.0, 55.0, 52.0, 60.0, 51.0],
    }
    result = measure_disturbance(service, observables, probe_interval_ms=args.interval)
    result["created_at"] = _now()
    db.insert_disturbance(result)
    _output(result, args)
    return 0


def cmd_tunnel(args: argparse.Namespace) -> int:
    """Detect barrier-penetrating request paths."""
    db = QuantumDatabase()
    topology = {
        "gateway": ["api"],
        "api": ["auth", "billing"],
        "auth": ["users"],
        "billing": ["payments"],
        "users": [],
        "payments": [],
    }

    traces = []
    if args.trace_file and Path(args.trace_file).exists():
        with open(args.trace_file, "r") as f:
            raw = json.load(f)
        for item in raw:
            spans = [Span(service=s["service"], tags=s.get("tags", {})) for s in item.get("spans", [])]
            traces.append(Trace(
                id=item.get("id", "unknown"),
                spans=spans,
                throughput_ratio=item.get("throughput_ratio", 1.0),
                tags=item.get("tags", []),
            ))
    else:
        # Default demo traces
        traces = [
            Trace(
                id="trace-1",
                spans=[
                    Span(service="gateway"),
                    Span(service="api"),
                    Span(service="auth"),
                    Span(service="users"),
                ],
                throughput_ratio=1.0,
                tags=[],
            ),
            Trace(
                id="trace-2",
                spans=[
                    Span(service="gateway"),
                    Span(service="users"),  # tunnel: should go through api -> auth
                ],
                throughput_ratio=0.8,
                tags=["cache"],
            ),
            Trace(
                id="trace-3",
                spans=[
                    Span(service="gateway"),
                    Span(service="api"),
                    Span(service="payments"),  # tunnel: should go through billing
                ],
                throughput_ratio=1.2,
                tags=["stale_route_table"],
            ),
        ]

    tunnels = find_tunneling_paths(traces, topology)
    for t in tunnels:
        t["created_at"] = _now()
    db.insert_tunneling_events(tunnels)
    _output(tunnels, args)
    return 0


def cmd_decoherence(args: argparse.Namespace) -> int:
    """Monitor consensus state coherence decay."""
    db = QuantumDatabase()
    node_states_history = [
        {
            "node-a": {"x": 1.0, "y": 0.0},
            "node-b": {"x": 0.99, "y": 0.01},
            "node-c": {"x": 0.98, "y": 0.02},
        },
        {
            "node-a": {"x": 1.0, "y": 0.0},
            "node-b": {"x": 0.95, "y": 0.05},
            "node-c": {"x": 0.90, "y": 0.10},
        },
    ]
    rho_history = [build_density_matrix(ns) for ns in node_states_history]
    result = decoherence_rate(rho_history, dt_ms=1000.0)
    result["cluster_id"] = args.cluster
    result["created_at"] = _now()
    db.insert_decoherence_log(result)
    _output(result, args)
    return 0


def cmd_state(args: argparse.Namespace) -> int:
    """Synthesize full mesh density matrix and quantum state report."""
    db = QuantumDatabase()
    services = [
        Service(id="gateway", name="Gateway"),
        Service(id="api", name="API"),
        Service(id="auth", name="Auth"),
        Service(id="users", name="Users"),
        Service(id="billing", name="Billing"),
        Service(id="payments", name="Payments"),
    ]

    wavefunctions = {}
    for svc in services:
        states = [
            Eigenstate(name="stable", latency_ms=50.0, error_rate=0.01),
            Eigenstate(name="canary", latency_ms=120.0, error_rate=0.05),
        ]
        wf = build_wavefunction(svc.id, states, [0.8, 0.2])
        wavefunctions[svc.id] = wf

    entanglements = []
    observations = {}
    for svc in services[:3]:
        observations[svc.id] = {
            "high_load": ObservationWindow(
                service_id=svc.id,
                condition="high_load",
                timestamps=[float(i * 1000) for i in range(20)],
            ),
            "low_load": ObservationWindow(
                service_id=svc.id,
                condition="low_load",
                timestamps=[float(i * 1000) for i in range(20)],
            ),
        }
    ent = bell_inequality_test([s.id for s in services[:3]], observations)
    entanglements.append(ent)

    disturbances = {}
    for svc in services:
        disturbances[svc.id] = measure_disturbance(
            svc, {"latency": [50.0, 52.0], "errors": [0.01, 0.02]}
        )

    tunnels = [
        {
            "trace_id": "demo",
            "tunnel": ("gateway", "users"),
            "barrier_height": 2.0,
            "barrier_width": 1.0,
            "request_energy": 0.8,
            "tunneling_probability": 0.2,
            "mechanism": "cache_hit_bypass",
            "severity": "warning",
        }
    ]

    decoherence = {
        "von_neumann_entropy": 0.5,
    }

    result = synthesize_mesh_density_matrix(
        services, wavefunctions, entanglements, disturbances, tunnels, decoherence
    )
    result["mesh_id"] = args.mesh or "default"
    result["created_at"] = _now()
    db.insert_density_matrix(result)
    _output(result, args)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantum",
        description="Quantum Physics for Distributed Systems State Analysis",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--format", choices=["human", "json"], default="human",
                        help="Output format")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    def _add_format(parser):
        parser.add_argument("--format", choices=["human", "json"], default="human",
                            help="Output format")
        return parser

    # superposition
    p_sup = subparsers.add_parser("superposition", help="Analyze service state superposition")
    p_sup.add_argument("--service", required=True, help="Service ID")
    _add_format(p_sup)
    p_sup.set_defaults(func=cmd_superposition)

    # entangle
    p_ent = subparsers.add_parser("entangle", help="Run Bell inequality test on service triplet")
    p_ent.add_argument("--triplet", required=True, help="Comma-separated triplet of service IDs")
    _add_format(p_ent)
    p_ent.set_defaults(func=cmd_entangle)

    # measure
    p_meas = subparsers.add_parser("measure", help="Quantify observer disturbance")
    p_meas.add_argument("--service", required=True, help="Service ID")
    p_meas.add_argument("--probe", default="metrics", help="Probe type")
    p_meas.add_argument("--interval", type=int, default=1000, help="Probe interval in ms")
    _add_format(p_meas)
    p_meas.set_defaults(func=cmd_measure)

    # tunnel
    p_tun = subparsers.add_parser("tunnel", help="Detect barrier-penetrating request paths")
    p_tun.add_argument("--trace-file", help="Path to trace JSON file")
    _add_format(p_tun)
    p_tun.set_defaults(func=cmd_tunnel)

    # decoherence
    p_dec = subparsers.add_parser("decoherence", help="Monitor consensus state coherence decay")
    p_dec.add_argument("--cluster", required=True, help="Cluster ID")
    _add_format(p_dec)
    p_dec.set_defaults(func=cmd_decoherence)

    # state
    p_state = subparsers.add_parser("state", help="Synthesize full mesh density matrix")
    p_state.add_argument("--mesh", help="Mesh configuration ID")
    _add_format(p_state)
    p_state.set_defaults(func=cmd_state)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
