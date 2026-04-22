import math

import pytest

from quantum.decoherence import (
    approximate_eigenvalues,
    build_density_matrix,
    clock_skew_detected,
    decoherence_rate,
    diagnose_decoherence_sources,
    gc_pause_detected,
    partition_event_detected,
)


class TestBuildDensityMatrix:
    def test_single_node(self):
        states = {"node-a": {"x": 1.0, "y": 0.0}}
        rho = build_density_matrix(states)
        assert len(rho) == 2
        assert math.isclose(rho[0][0], 1.0, rel_tol=1e-9)
        assert math.isclose(rho[1][1], 0.0, abs_tol=1e-9)

    def test_two_nodes_identical(self):
        states = {
            "node-a": {"x": 1.0, "y": 0.0},
            "node-b": {"x": 1.0, "y": 0.0},
        }
        rho = build_density_matrix(states)
        assert len(rho) == 2
        assert math.isclose(rho[0][0], 1.0, rel_tol=1e-9)
        assert math.isclose(rho[1][1], 0.0, abs_tol=1e-9)

    def test_two_nodes_orthogonal(self):
        states = {
            "node-a": {"x": 1.0, "y": 0.0},
            "node-b": {"x": 0.0, "y": 1.0},
        }
        rho = build_density_matrix(states)
        assert len(rho) == 2
        assert math.isclose(rho[0][0], 0.5, rel_tol=1e-9)
        assert math.isclose(rho[1][1], 0.5, rel_tol=1e-9)

    def test_empty(self):
        assert build_density_matrix({}) == []

    def test_trace_near_one(self):
        states = {
            "node-a": {"x": 1.0, "y": 0.0},
            "node-b": {"x": 0.0, "y": 1.0},
        }
        rho = build_density_matrix(states)
        trace = sum(rho[i][i] for i in range(len(rho)))
        assert math.isclose(trace, 1.0, rel_tol=1e-6)


class TestPartitionEventDetected:
    def test_no_history(self):
        assert partition_event_detected([]) is False

    def test_single_history(self):
        rho = [[0.5, 0.5], [0.5, 0.5]]
        assert partition_event_detected([rho]) is False

    def test_sudden_drop_detected(self):
        rho1 = [[0.5, 0.5], [0.5, 0.5]]
        rho2 = [[0.5, 0.01], [0.01, 0.5]]
        assert partition_event_detected([rho1, rho2]) is True

    def test_no_drop(self):
        rho1 = [[0.5, 0.5], [0.5, 0.5]]
        rho2 = [[0.5, 0.4], [0.4, 0.5]]
        assert partition_event_detected([rho1, rho2]) is False


class TestClockSkewDetected:
    def test_no_history(self):
        assert clock_skew_detected([]) is False

    def test_two_samples(self):
        rho1 = [[0.5, 0.5], [0.5, 0.5]]
        rho2 = [[0.5, 0.4], [0.4, 0.5]]
        assert clock_skew_detected([rho1, rho2]) is False

    def test_monotonic_decrease(self):
        rho1 = [[0.5, 0.5], [0.5, 0.5]]
        rho2 = [[0.5, 0.4], [0.4, 0.5]]
        rho3 = [[0.5, 0.3], [0.3, 0.5]]
        assert clock_skew_detected([rho1, rho2, rho3]) is True

    def test_non_monotonic(self):
        rho1 = [[0.5, 0.5], [0.5, 0.5]]
        rho2 = [[0.5, 0.3], [0.3, 0.5]]
        rho3 = [[0.5, 0.4], [0.4, 0.5]]
        assert clock_skew_detected([rho1, rho2, rho3]) is False


class TestGcPauseDetected:
    def test_no_history(self):
        assert gc_pause_detected([]) is False

    def test_single_history(self):
        rho = [[0.5, 0.5], [0.5, 0.5]]
        assert gc_pause_detected([rho]) is False

    def test_partial_drop(self):
        rho1 = [[0.5, 0.5], [0.5, 0.5]]
        rho2 = [[0.5, 0.35], [0.35, 0.5]]
        assert gc_pause_detected([rho1, rho2]) is True

    def test_large_drop(self):
        rho1 = [[0.5, 0.5], [0.5, 0.5]]
        rho2 = [[0.5, 0.01], [0.01, 0.5]]
        assert gc_pause_detected([rho1, rho2]) is False  # too large, partition instead


class TestDiagnoseDecoherenceSources:
    def test_no_sources(self):
        rho = [[0.5, 0.5], [0.5, 0.5]]
        assert diagnose_decoherence_sources([rho]) == []

    def test_partition(self):
        rho1 = [[0.5, 0.5], [0.5, 0.5]]
        rho2 = [[0.5, 0.01], [0.01, 0.5]]
        assert "network_partition" in diagnose_decoherence_sources([rho1, rho2])

    def test_clock_skew(self):
        rho1 = [[0.5, 0.5], [0.5, 0.5]]
        rho2 = [[0.5, 0.4], [0.4, 0.5]]
        rho3 = [[0.5, 0.3], [0.3, 0.5]]
        assert "clock_skew" in diagnose_decoherence_sources([rho1, rho2, rho3])


class TestDecoherenceRate:
    def test_coherent_state(self):
        rho1 = [[1.0, 0.0], [0.0, 0.0]]
        rho2 = [[0.99, 0.01], [0.01, 0.01]]
        result = decoherence_rate([rho1, rho2], dt_ms=1000.0)
        assert result["state"] in ("coherent", "decohering", "classical_mixture")
        assert "T2_ms" in result
        assert "von_neumann_entropy" in result
        assert "causes" in result

    def test_infinite_t2_when_no_decay(self):
        rho1 = [[0.5, 0.5], [0.5, 0.5]]
        rho2 = [[0.5, 0.5], [0.5, 0.5]]
        result = decoherence_rate([rho1, rho2], dt_ms=1000.0)
        assert result["T2_ms"] == float("inf")

    def test_empty_history(self):
        result = decoherence_rate([], dt_ms=1000.0)
        assert result["T2_ms"] == float("inf")
        assert result["current_coherence"] == 0.0

    def test_single_history(self):
        rho = [[0.5, 0.5], [0.5, 0.5]]
        result = decoherence_rate([rho], dt_ms=1000.0)
        assert result["T2_ms"] == float("inf")

    def test_classical_mixture(self):
        rho1 = [[0.5, 0.5], [0.5, 0.5]]
        rho2 = [[0.5, 0.01], [0.01, 0.5]]
        result = decoherence_rate([rho1, rho2], dt_ms=10.0)
        assert result["state"] == "classical_mixture"

    def test_entropy_bounds(self):
        rho1 = [[0.5, 0.5], [0.5, 0.5]]
        result = decoherence_rate([rho1], dt_ms=1000.0)
        assert 0.0 <= result["von_neumann_entropy"] <= result["max_entropy"]
