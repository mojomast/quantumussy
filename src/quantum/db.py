"""SQLite storage backend for Quantum."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = Path.home() / ".quantum.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS wavefunctions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    service_id TEXT NOT NULL,
    psi TEXT NOT NULL,
    uncertainty_latency REAL,
    uncertainty_error REAL,
    expected_latency REAL,
    expected_error_rate REAL,
    purity REAL,
    is_pure INTEGER,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS eigenstates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    service_id TEXT NOT NULL,
    name TEXT NOT NULL,
    latency_ms REAL,
    error_rate REAL,
    throughput_rps REAL
);

CREATE TABLE IF NOT EXISTS entanglements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    triplet TEXT NOT NULL,
    S_value REAL,
    classical_bound REAL,
    quantum_bound REAL,
    is_entangled INTEGER,
    entanglement_strength REAL,
    likely_mechanism TEXT,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS disturbances (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    service TEXT NOT NULL,
    probe_interval_ms INTEGER,
    disturbance_matrix TEXT,
    uncertainty_products TEXT,
    most_disturbed REAL,
    recommendation TEXT,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS tunneling_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT NOT NULL,
    src TEXT NOT NULL,
    dst TEXT NOT NULL,
    barrier_height REAL,
    barrier_width REAL,
    request_energy REAL,
    tunneling_probability REAL,
    mechanism TEXT,
    severity TEXT,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS decoherence_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_id TEXT NOT NULL,
    T2_ms REAL,
    current_coherence REAL,
    von_neumann_entropy REAL,
    max_entropy REAL,
    state TEXT,
    causes TEXT,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS density_matrices (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mesh_id TEXT NOT NULL,
    dimension INTEGER,
    density_matrix TEXT,
    eigenvalues TEXT,
    von_neumann_entropy REAL,
    max_entropy REAL,
    purity REAL,
    is_pure INTEGER,
    is_separable INTEGER,
    top_entangled_pairs TEXT,
    decoherence_contribution REAL,
    tunneling_contribution REAL,
    mesh_quantum_state TEXT,
    created_at TEXT
);
"""


class QuantumDatabase:
    """Manages SQLite persistence for Quantum analyses."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or DEFAULT_DB_PATH
        self._init_db()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            conn.commit()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def insert_wavefunction(self, record: Dict[str, Any]) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO wavefunctions
                (service_id, psi, uncertainty_latency, uncertainty_error,
                 expected_latency, expected_error_rate, purity, is_pure, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["service"],
                    json.dumps(record.get("psi", [])),
                    record.get("uncertainty_latency"),
                    record.get("uncertainty_error"),
                    record.get("expected_latency"),
                    record.get("expected_error_rate"),
                    record.get("purity"),
                    1 if record.get("is_pure") else 0,
                    record.get("created_at"),
                ),
            )
            conn.commit()
            return cursor.lastrowid or 0

    def insert_entanglement(self, record: Dict[str, Any]) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO entanglements
                (triplet, S_value, classical_bound, quantum_bound,
                 is_entangled, entanglement_strength, likely_mechanism, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    json.dumps(record.get("triplet", [])),
                    record.get("S_value"),
                    record.get("classical_bound"),
                    record.get("quantum_bound"),
                    1 if record.get("is_entangled") else 0,
                    record.get("entanglement_strength"),
                    record.get("likely_mechanism"),
                    record.get("created_at"),
                ),
            )
            conn.commit()
            return cursor.lastrowid or 0

    def insert_disturbance(self, record: Dict[str, Any]) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO disturbances
                (service, probe_interval_ms, disturbance_matrix,
                 uncertainty_products, most_disturbed, recommendation, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.get("service"),
                    record.get("probe_interval_ms"),
                    json.dumps(record.get("disturbance_matrix", {})),
                    json.dumps(record.get("uncertainty_products", [])),
                    record.get("most_disturbed"),
                    record.get("recommendation"),
                    record.get("created_at"),
                ),
            )
            conn.commit()
            return cursor.lastrowid or 0

    def insert_tunneling_events(self, records: List[Dict[str, Any]]) -> int:
        with self._connect() as conn:
            for record in records:
                conn.execute(
                    """
                    INSERT INTO tunneling_events
                    (trace_id, src, dst, barrier_height, barrier_width,
                     request_energy, tunneling_probability, mechanism, severity, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["trace_id"],
                        record["tunnel"][0],
                        record["tunnel"][1],
                        record.get("barrier_height"),
                        record.get("barrier_width"),
                        record.get("request_energy"),
                        record.get("tunneling_probability"),
                        record.get("mechanism"),
                        record.get("severity"),
                        record.get("created_at"),
                    ),
                )
            conn.commit()
        return len(records)

    def insert_decoherence_log(self, record: Dict[str, Any]) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO decoherence_logs
                (cluster_id, T2_ms, current_coherence, von_neumann_entropy,
                 max_entropy, state, causes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.get("cluster_id"),
                    record.get("T2_ms"),
                    record.get("current_coherence"),
                    record.get("von_neumann_entropy"),
                    record.get("max_entropy"),
                    record.get("state"),
                    json.dumps(record.get("causes", [])),
                    record.get("created_at"),
                ),
            )
            conn.commit()
            return cursor.lastrowid or 0

    def insert_density_matrix(self, record: Dict[str, Any]) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO density_matrices
                (mesh_id, dimension, density_matrix, eigenvalues, von_neumann_entropy,
                 max_entropy, purity, is_pure, is_separable, top_entangled_pairs,
                 decoherence_contribution, tunneling_contribution, mesh_quantum_state, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.get("mesh_id"),
                    record.get("dimension"),
                    json.dumps(record.get("density_matrix", [])),
                    json.dumps(record.get("eigenvalues", [])),
                    record.get("von_neumann_entropy"),
                    record.get("max_entropy"),
                    record.get("purity"),
                    1 if record.get("is_pure") else 0,
                    1 if record.get("is_separable") else 0,
                    json.dumps(record.get("top_entangled_pairs", [])),
                    record.get("decoherence_contribution"),
                    record.get("tunneling_contribution"),
                    record.get("mesh_quantum_state"),
                    record.get("created_at"),
                ),
            )
            conn.commit()
            return cursor.lastrowid or 0

    def list_wavefunctions(self, service_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if service_id:
                rows = conn.execute(
                    "SELECT * FROM wavefunctions WHERE service_id = ? ORDER BY created_at DESC",
                    (service_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM wavefunctions ORDER BY created_at DESC"
                ).fetchall()
            return [_row_to_dict(r) for r in rows]

    def list_entanglements(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM entanglements ORDER BY created_at DESC").fetchall()
            return [_row_to_dict(r) for r in rows]

    def list_tunneling_events(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM tunneling_events ORDER BY created_at DESC").fetchall()
            return [_row_to_dict(r) for r in rows]


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    d: Dict[str, Any] = {}
    for key in row.keys():
        val = row[key]
        if key in ("psi", "disturbance_matrix", "uncertainty_products",
                   "triplet", "causes", "density_matrix", "eigenvalues",
                   "top_entangled_pairs") and isinstance(val, str):
            try:
                d[key] = json.loads(val)
            except json.JSONDecodeError:
                d[key] = val
        elif key in ("is_pure", "is_entangled", "is_separable") and val is not None:
            d[key] = bool(val)
        else:
            d[key] = val
    return d
