import math

import pytest

from quantum.entanglement import (
    bell_inequality_test,
    bin_events,
    correlation,
    infer_entanglement_mechanism,
    latency_correlation_peaks_at_zero,
)
from quantum.models import ObservationWindow


class TestBinEvents:
    def test_empty(self):
        assert bin_events([], 1000) == [0] * 100

    def test_single_event(self):
        result = bin_events([0.5], 1000)
        assert result[0] == 1
        assert sum(result) == 1

    def test_multiple_events_same_window(self):
        result = bin_events([0.0, 0.5, 0.9], 1000)
        assert result[0] == 3

    def test_events_different_windows(self):
        result = bin_events([0.0, 1.1, 2.2], 1000)
        assert result[0] == 1
        assert result[1] == 1
        assert result[2] == 1


class TestCorrelation:
    def test_perfect_positive(self):
        obs_a = ObservationWindow(
            service_id="a",
            condition="test",
            timestamps=[float(i) for i in range(10)],
        )
        obs_b = ObservationWindow(
            service_id="b",
            condition="test",
            timestamps=[float(i) for i in range(10)],
        )
        result = correlation(obs_a, obs_b, window_ms=100)
        assert math.isclose(result, 1.0, rel_tol=1e-9)

    def test_correlation_bounds(self):
        # Correlation must always be in [-1, 1]
        obs_a = ObservationWindow(
            service_id="a",
            condition="test",
            timestamps=[float(i) for i in range(50)],
        )
        obs_b = ObservationWindow(
            service_id="b",
            condition="test",
            timestamps=[float(i) for i in range(100, 150)],
        )
        result = correlation(obs_a, obs_b, window_ms=1000)
        assert -1.0 <= result <= 1.0

    def test_no_events(self):
        obs_a = ObservationWindow(service_id="a", condition="test")
        obs_b = ObservationWindow(service_id="b", condition="test")
        assert correlation(obs_a, obs_b) == 0.0

    def test_zero_variance(self):
        # One side has no events -> zero variance -> correlation 0
        obs_a = ObservationWindow(
            service_id="a",
            condition="test",
            timestamps=[0.0, 1.0, 2.0],
        )
        obs_b = ObservationWindow(service_id="b", condition="test")
        result = correlation(obs_a, obs_b, window_ms=1000)
        assert result == 0.0


class TestInferEntanglementMechanism:
    def test_shared_db(self):
        observations = {
            "svc-a": {"tags": ["db_pool", "postgres"]},
            "svc-b": {"tags": ["db_pool", "mysql"]},
            "svc-c": {"tags": ["db_pool", "redis"]},
        }
        result = infer_entanglement_mechanism(["svc-a", "svc-b", "svc-c"], observations)
        assert result == "shared_database_connection_pool"

    def test_cache_stampede(self):
        observations = {
            "svc-a": {"tags": ["cache", "redis"]},
            "svc-b": {"tags": ["cache", "memcached"]},
            "svc-c": {"tags": ["cache", "redis"]},
        }
        result = infer_entanglement_mechanism(["svc-a", "svc-b", "svc-c"], observations)
        assert result == "cache_stampede"

    def test_unknown(self):
        observations = {
            "svc-a": {"tags": ["api"]},
            "svc-b": {"tags": ["worker"]},
        }
        result = infer_entanglement_mechanism(["svc-a", "svc-b"], observations)
        assert result == "synchronous_retry_cascade"


class TestLatencyCorrelationPeaksAtZero:
    def test_returns_true(self):
        assert latency_correlation_peaks_at_zero(["a", "b"], {}) is True


class TestBellInequalityTest:
    def test_basic_structure(self):
        observations = {
            "a": {
                "high_load": ObservationWindow(
                    service_id="a", condition="high_load", timestamps=[float(i) for i in range(20)]
                ),
                "low_load": ObservationWindow(
                    service_id="a", condition="low_load", timestamps=[float(i) for i in range(20)]
                ),
            },
            "b": {
                "high_load": ObservationWindow(
                    service_id="b", condition="high_load", timestamps=[float(i) for i in range(20)]
                ),
                "low_load": ObservationWindow(
                    service_id="b", condition="low_load", timestamps=[float(i) for i in range(20)]
                ),
            },
            "c": {
                "high_load": ObservationWindow(
                    service_id="c", condition="high_load", timestamps=[float(i) for i in range(20)]
                ),
                "low_load": ObservationWindow(
                    service_id="c", condition="low_load", timestamps=[float(i) for i in range(20)]
                ),
            },
        }
        result = bell_inequality_test(["a", "b", "c"], observations)
        assert "triplet" in result
        assert "S_value" in result
        assert "classical_bound" in result
        assert "quantum_bound" in result
        assert "is_entangled" in result
        assert "entanglement_strength" in result
        assert "likely_mechanism" in result
        assert result["classical_bound"] == 2.0
        assert result["quantum_bound"] == 2.0 * math.sqrt(2)

    def test_insufficient_services_raises(self):
        with pytest.raises(ValueError, match="at least 3"):
            bell_inequality_test(["a", "b"], {})

    def test_entanglement_strength_bounds(self):
        observations = {
            "a": {
                "high_load": ObservationWindow(service_id="a", condition="high_load"),
                "low_load": ObservationWindow(service_id="a", condition="low_load"),
            },
            "b": {
                "high_load": ObservationWindow(service_id="b", condition="high_load"),
                "low_load": ObservationWindow(service_id="b", condition="low_load"),
            },
            "c": {
                "high_load": ObservationWindow(service_id="c", condition="high_load"),
                "low_load": ObservationWindow(service_id="c", condition="low_load"),
            },
        }
        result = bell_inequality_test(["a", "b", "c"], observations)
        assert 0.0 <= result["entanglement_strength"] <= 1.0
