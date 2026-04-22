import math

import pytest

from quantum.density_matrix import (
    classify_mesh_state,
    quantum_mutual_information,
    service_index,
    synthesize_mesh_density_matrix,
)
from quantum.models import Service


class TestServiceIndex:
    def test_found(self):
        services = [Service(id="a"), Service(id="b")]
        assert service_index("a", services) == 0
        assert service_index("b", services) == 1

    def test_not_found(self):
        services = [Service(id="a")]
        assert service_index("b", services) is None

    def test_empty(self):
        assert service_index("a", []) is None


class TestQuantumMutualInformation:
    def test_zero_rho(self):
        rho = [[0.0, 0.0], [0.0, 0.0]]
        result = quantum_mutual_information(rho, 0, 0)
        assert result >= 0.0

    def test_identity_rho(self):
        rho = [[1.0, 0.0], [0.0, 0.0]]
        result = quantum_mutual_information(rho, 0, 0)
        assert result >= 0.0

    def test_larger_matrix(self):
        rho = [
            [0.25, 0.0, 0.0, 0.0],
            [0.0, 0.25, 0.0, 0.0],
            [0.0, 0.0, 0.25, 0.0],
            [0.0, 0.0, 0.0, 0.25],
        ]
        result = quantum_mutual_information(rho, 0, 1)
        assert result >= 0.0


class TestClassifyMeshState:
    def test_quantum_pure_state(self):
        assert classify_mesh_state(0.95, 0.1, 0) == "quantum_pure_state"

    def test_quantum_mixed_state(self):
        assert classify_mesh_state(0.7, 0.5, 1) == "quantum_mixed_state"

    def test_classical_mixture(self):
        assert classify_mesh_state(0.3, math.log(5), 0) == "classical_mixture"

    def test_decohering_superposition(self):
        assert classify_mesh_state(0.3, 0.5, 0) == "decohering_superposition"


class TestSynthesizeMeshDensityMatrix:
    def test_basic_structure(self):
        services = [Service(id="a"), Service(id="b")]
        wavefunctions = {
            "a": {"purity": 0.9},
            "b": {"purity": 0.8},
        }
        entanglements = []
        disturbances = {}
        tunnels = []
        decoherence = {"von_neumann_entropy": 0.1}
        result = synthesize_mesh_density_matrix(
            services, wavefunctions, entanglements, disturbances, tunnels, decoherence
        )
        assert result["dimension"] == 4
        assert "density_matrix" in result
        assert "eigenvalues" in result
        assert "von_neumann_entropy" in result
        assert "purity" in result
        assert "mesh_quantum_state" in result

    def test_trace_normalized(self):
        services = [Service(id="a")]
        wavefunctions = {"a": {"purity": 1.0}}
        result = synthesize_mesh_density_matrix(
            services, wavefunctions, [], {}, [], {"von_neumann_entropy": 0.0}
        )
        rho = result["density_matrix"]
        trace = sum(rho[i][i] for i in range(len(rho)))
        assert math.isclose(trace, 1.0, rel_tol=1e-6)

    def test_entanglement_populates_off_diagonal(self):
        services = [Service(id="a"), Service(id="b")]
        wavefunctions = {"a": {"purity": 0.9}, "b": {"purity": 0.9}}
        entanglements = [
            {"triplet": ("a", "b", "c"), "entanglement_strength": 0.5}
        ]
        result = synthesize_mesh_density_matrix(
            services, wavefunctions, entanglements, {}, [], {"von_neumann_entropy": 0.1}
        )
        rho = result["density_matrix"]
        # After trace normalization (trace = 0.9+0.1+0.9+0.1 = 2.0), 0.5 becomes 0.25
        assert rho[0][2] == 0.25
        assert rho[2][0] == 0.25

    def test_purity_calculation(self):
        services = [Service(id="a")]
        wavefunctions = {"a": {"purity": 1.0}}
        result = synthesize_mesh_density_matrix(
            services, wavefunctions, [], {}, [], {"von_neumann_entropy": 0.0}
        )
        assert result["purity"] > 0.95
        assert result["is_pure"] is True

    def test_top_entangled_pairs(self):
        services = [Service(id="a"), Service(id="b"), Service(id="c")]
        wavefunctions = {s.id: {"purity": 0.9} for s in services}
        entanglements = [
            {"triplet": ("a", "b", "c"), "entanglement_strength": 0.5}
        ]
        result = synthesize_mesh_density_matrix(
            services, wavefunctions, entanglements, {}, [], {"von_neumann_entropy": 0.1}
        )
        assert len(result["top_entangled_pairs"]) <= 5

    def test_empty_services(self):
        result = synthesize_mesh_density_matrix(
            [], {}, [], {}, [], {"von_neumann_entropy": 0.0}
        )
        assert result["dimension"] == 0
        assert result["density_matrix"] == []

    def test_missing_wavefunction_defaults(self):
        services = [Service(id="a")]
        result = synthesize_mesh_density_matrix(
            services, {}, [], {}, [], {"von_neumann_entropy": 0.0}
        )
        rho = result["density_matrix"]
        assert math.isclose(rho[0][0], 0.5, rel_tol=1e-9)
        assert math.isclose(rho[1][1], 0.5, rel_tol=1e-9)
