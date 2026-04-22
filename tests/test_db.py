import json
import tempfile
from pathlib import Path

import pytest

from quantum.db import QuantumDatabase


@pytest.fixture
def temp_db():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = Path(f.name)
    db = QuantumDatabase(db_path=db_path)
    yield db
    db_path.unlink(missing_ok=True)


class TestInsertAndRetrieve:
    def test_insert_wavefunction(self, temp_db):
        record = {
            "service": "svc-1",
            "psi": [{"coefficient": 0.8, "eigenstate": "stable", "probability": 0.64}],
            "uncertainty_latency": 10.0,
            "uncertainty_error": 0.01,
            "expected_latency": 50.0,
            "expected_error_rate": 0.02,
            "purity": 0.9,
            "is_pure": True,
            "created_at": "2024-01-01T00:00:00+00:00",
        }
        rowid = temp_db.insert_wavefunction(record)
        assert rowid > 0

    def test_list_wavefunctions(self, temp_db):
        record = {
            "service": "svc-1",
            "psi": [],
            "purity": 0.9,
            "is_pure": True,
            "created_at": "2024-01-01T00:00:00+00:00",
        }
        temp_db.insert_wavefunction(record)
        results = temp_db.list_wavefunctions()
        assert len(results) == 1
        assert results[0]["service_id"] == "svc-1"

    def test_list_wavefunctions_by_service(self, temp_db):
        temp_db.insert_wavefunction({
            "service": "svc-a", "psi": [], "purity": 0.9, "is_pure": True,
            "created_at": "2024-01-01T00:00:00+00:00",
        })
        temp_db.insert_wavefunction({
            "service": "svc-b", "psi": [], "purity": 0.8, "is_pure": False,
            "created_at": "2024-01-01T00:00:00+00:00",
        })
        results = temp_db.list_wavefunctions("svc-a")
        assert len(results) == 1
        assert results[0]["service_id"] == "svc-a"

    def test_insert_entanglement(self, temp_db):
        record = {
            "triplet": ("a", "b", "c"),
            "S_value": 2.5,
            "classical_bound": 2.0,
            "quantum_bound": 2.828,
            "is_entangled": True,
            "entanglement_strength": 0.5,
            "likely_mechanism": "shared_db",
            "created_at": "2024-01-01T00:00:00+00:00",
        }
        rowid = temp_db.insert_entanglement(record)
        assert rowid > 0
        results = temp_db.list_entanglements()
        assert len(results) == 1
        assert results[0]["is_entangled"] is True

    def test_insert_disturbance(self, temp_db):
        record = {
            "service": "svc-1",
            "probe_interval_ms": 1000,
            "disturbance_matrix": {"cpu": {"memory": 0.1}},
            "uncertainty_products": [{"pair": ("cpu", "memory"), "product": 0.01, "violates_classical": False}],
            "most_disturbed": 0.1,
            "recommendation": "optimal",
            "created_at": "2024-01-01T00:00:00+00:00",
        }
        rowid = temp_db.insert_disturbance(record)
        assert rowid > 0

    def test_insert_tunneling_events(self, temp_db):
        records = [
            {
                "trace_id": "t1",
                "tunnel": ("a", "b"),
                "barrier_height": 2.0,
                "barrier_width": 1.0,
                "request_energy": 0.5,
                "tunneling_probability": 0.1,
                "mechanism": "cache",
                "severity": "warning",
                "created_at": "2024-01-01T00:00:00+00:00",
            }
        ]
        count = temp_db.insert_tunneling_events(records)
        assert count == 1
        results = temp_db.list_tunneling_events()
        assert len(results) == 1
        assert results[0]["src"] == "a"

    def test_insert_decoherence_log(self, temp_db):
        record = {
            "cluster_id": "cluster-1",
            "T2_ms": 500.0,
            "current_coherence": 0.3,
            "von_neumann_entropy": 0.5,
            "max_entropy": 1.0,
            "state": "decohering",
            "causes": ["clock_skew"],
            "created_at": "2024-01-01T00:00:00+00:00",
        }
        rowid = temp_db.insert_decoherence_log(record)
        assert rowid > 0

    def test_insert_density_matrix(self, temp_db):
        record = {
            "mesh_id": "mesh-1",
            "dimension": 4,
            "density_matrix": [[0.5, 0.0], [0.0, 0.5]],
            "eigenvalues": [0.5, 0.5],
            "von_neumann_entropy": 0.693,
            "max_entropy": 1.386,
            "purity": 0.5,
            "is_pure": False,
            "is_separable": True,
            "top_entangled_pairs": [],
            "decoherence_contribution": 0.1,
            "tunneling_contribution": 0.0,
            "mesh_quantum_state": "quantum_mixed_state",
            "created_at": "2024-01-01T00:00:00+00:00",
        }
        rowid = temp_db.insert_density_matrix(record)
        assert rowid > 0


class TestJsonRoundTrip:
    def test_wavefunction_psi_roundtrip(self, temp_db):
        psi = [{"coefficient": 0.8, "eigenstate": "stable", "probability": 0.64}]
        record = {
            "service": "svc-1",
            "psi": psi,
            "purity": 0.9,
            "is_pure": True,
            "created_at": "2024-01-01T00:00:00+00:00",
        }
        temp_db.insert_wavefunction(record)
        results = temp_db.list_wavefunctions()
        assert results[0]["psi"] == psi

    def test_entanglement_triplet_roundtrip(self, temp_db):
        record = {
            "triplet": ("a", "b", "c"),
            "S_value": 2.5,
            "classical_bound": 2.0,
            "quantum_bound": 2.828,
            "is_entangled": True,
            "entanglement_strength": 0.5,
            "likely_mechanism": "shared_db",
            "created_at": "2024-01-01T00:00:00+00:00",
        }
        temp_db.insert_entanglement(record)
        results = temp_db.list_entanglements()
        assert results[0]["triplet"] == ["a", "b", "c"]
