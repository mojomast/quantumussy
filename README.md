# Quantum — Quantum Physics for Distributed Systems State Analysis

Quantum applies the mathematical formalism of quantum mechanics to analyze distributed systems. Services in superposition, hidden entanglement across the mesh, measurement-induced disturbance, tunneling through routing barriers, and decoherence of consensus state are all modeled using real quantum physics: wavefunctions, density matrices, Bell inequalities, WKB approximations, and von Neumann entropy.

## Overview

Traditional monitoring tools treat distributed systems as classical mechanical systems with definite states and deterministic paths. Quantum recognizes that modern service meshes exhibit behaviors analogous to quantum systems:

- **Superposition** — A service during canary deployment exists in multiple states simultaneously
- **Entanglement** — Hidden coupling between services creates correlations stronger than any classical topology edge can explain
- **Measurement Disturbance** — Health checks and metric scraping alter the very behavior they measure
- **Tunneling** — Requests bypass architectural barriers via caches, CDNs, and stale routes
- **Decoherence** — Distributed consensus states decay continuously due to network noise, clock skew, and GC pauses

Quantum provides six instruments that map these phenomena to actual quantum mechanical equations, producing a unified "Quantum State Report" of your entire mesh.

## Installation

```bash
pip install .
```

Requires Python 3.10 or later. No external dependencies — all matrix math uses the Python standard library.

## Usage

### CLI

```bash
# Analyze a service's superposition state
quantum superposition --service api-gateway --format json

# Run a Bell inequality test on a service triplet
quantum entangle --triplet service-a,service-b,service-c

# Quantify measurement disturbance
quantum measure --service api-gateway --probe metrics --interval 5000

# Detect tunneling request paths
quantum tunnel --trace-file traces.json

# Monitor decoherence of a consensus cluster
quantum decoherence --cluster etcd-prod

# Synthesize full mesh density matrix
quantum state --mesh production
```

### Python API

```python
from quantum.models import Eigenstate, Service, Trace, Span
from quantum.wavefunction import build_wavefunction
from quantum.entanglement import bell_inequality_test
from quantum.tunneling import find_tunneling_paths
from quantum.density_matrix import synthesize_mesh_density_matrix

# Wavefunction for a service in canary
states = [
    Eigenstate(name="stable", latency_ms=50.0, error_rate=0.01),
    Eigenstate(name="canary", latency_ms=120.0, error_rate=0.05),
]
wf = build_wavefunction("api", states, [0.8, 0.2])
print(wf["purity"], wf["expected_latency"])

# Detect entanglement
observations = {...}
result = bell_inequality_test(["a", "b", "c"], observations)
print(result["is_entangled"], result["S_value"])

# Find tunneling paths
topology = {"gateway": ["api"], "api": ["auth"], "auth": []}
traces = [Trace(id="t1", spans=[Span("gateway"), Span("auth")])]
tunnels = find_tunneling_paths(traces, topology)
```

## Architecture

```
quantum/
├── __init__.py          # Package version
├── __main__.py          # python -m quantum entry point
├── cli.py               # argparse-based CLI
├── db.py                # SQLite persistence layer
├── models.py            # Dataclasses: Service, Eigenstate, Trace, etc.
├── utils.py             # Matrix utilities (eigenvalues, multiplication)
├── wavefunction.py      # Instrument 1: Wavefunction Analyzer
├── entanglement.py      # Instrument 2: Entanglement Cartographer
├── disturbance.py       # Instrument 3: Measurement Disturbance Tracker
├── tunneling.py         # Instrument 4: Tunneling Pathfinder
├── decoherence.py       # Instrument 5: Decoherence Monitor
└── density_matrix.py    # Instrument 6: Density Matrix Synthesizer
```

### Storage

Results are persisted to `~/.quantum.db` (configurable) with tables for each instrument:

- `wavefunctions` — service superposition states
- `entanglements` — Bell inequality test results
- `disturbances` — disturbance matrices
- `tunneling_events` — anomalous request paths
- `decoherence_logs` — T₂ times and entropy
- `density_matrices` — composite mesh state snapshots

### Design Principles

1. **Stdlib only** — No NumPy, SciPy, or external matrix libraries
2. **Real quantum math** — Wavefunction normalization, Bell/CHSH inequalities, WKB approximation, von Neumann entropy, density matrix eigenvalues
3. **SQLite backend** — Zero-configuration persistence
4. **JSON + human output** — Pipe-friendly or readable in the terminal
