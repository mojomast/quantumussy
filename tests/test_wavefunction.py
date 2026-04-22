import math

import pytest

from quantum.models import Eigenstate
from quantum.wavefunction import build_wavefunction, collapse_wavefunction, expectation, uncertainty


class TestExpectation:
    def test_single_state(self):
        states = [Eigenstate(name="s1", latency_ms=100.0)]
        coeffs = [1.0]
        assert expectation(states, coeffs, lambda s: s.latency_ms) == 100.0

    def test_two_states_equal_weights(self):
        states = [
            Eigenstate(name="s1", latency_ms=100.0),
            Eigenstate(name="s2", latency_ms=200.0),
        ]
        coeffs = [1 / math.sqrt(2), 1 / math.sqrt(2)]
        result = expectation(states, coeffs, lambda s: s.latency_ms)
        assert math.isclose(result, 150.0, rel_tol=1e-9)

    def test_zero_coefficients(self):
        states = [Eigenstate(name="s1", latency_ms=100.0)]
        coeffs = [0.0]
        assert expectation(states, coeffs, lambda s: s.latency_ms) == 0.0


class TestUncertainty:
    def test_single_state_zero_uncertainty(self):
        states = [Eigenstate(name="s1", latency_ms=100.0)]
        coeffs = [1.0]
        assert uncertainty(states, coeffs, lambda s: s.latency_ms) == 0.0

    def test_two_states_nonzero_uncertainty(self):
        states = [
            Eigenstate(name="s1", latency_ms=0.0),
            Eigenstate(name="s2", latency_ms=100.0),
        ]
        coeffs = [1 / math.sqrt(2), 1 / math.sqrt(2)]
        result = uncertainty(states, coeffs, lambda s: s.latency_ms)
        assert math.isclose(result, 50.0, rel_tol=1e-9)

    def test_uncertainty_non_negative(self):
        states = [
            Eigenstate(name="s1", latency_ms=10.0),
            Eigenstate(name="s2", latency_ms=20.0),
        ]
        coeffs = [0.6, 0.8]
        assert uncertainty(states, coeffs, lambda s: s.latency_ms) >= 0.0


class TestBuildWavefunction:
    def test_basic_structure(self):
        states = [
            Eigenstate(name="stable", latency_ms=50.0, error_rate=0.01),
            Eigenstate(name="canary", latency_ms=100.0, error_rate=0.05),
        ]
        weights = [0.8, 0.2]
        wf = build_wavefunction("svc-1", states, weights)
        assert wf["service"] == "svc-1"
        assert len(wf["psi"]) == 2
        assert "purity" in wf
        assert "is_pure" in wf

    def test_normalization(self):
        states = [
            Eigenstate(name="a", latency_ms=10.0),
            Eigenstate(name="b", latency_ms=20.0),
        ]
        weights = [3.0, 4.0]
        wf = build_wavefunction("svc", states, weights)
        total_prob = sum(p["probability"] for p in wf["psi"])
        assert math.isclose(total_prob, 1.0, rel_tol=1e-9)

    def test_expected_values(self):
        states = [
            Eigenstate(name="a", latency_ms=0.0, error_rate=0.0),
            Eigenstate(name="b", latency_ms=100.0, error_rate=0.1),
        ]
        weights = [1.0, 1.0]
        wf = build_wavefunction("svc", states, weights)
        assert math.isclose(wf["expected_latency"], 50.0, rel_tol=1e-9)
        assert math.isclose(wf["expected_error_rate"], 0.05, rel_tol=1e-9)

    def test_purity_pure_state(self):
        states = [Eigenstate(name="only", latency_ms=10.0)]
        weights = [1.0]
        wf = build_wavefunction("svc", states, weights)
        assert wf["purity"] == 1.0
        assert wf["is_pure"] is True

    def test_purity_mixed_state(self):
        states = [
            Eigenstate(name="a", latency_ms=10.0),
            Eigenstate(name="b", latency_ms=20.0),
        ]
        weights = [1.0, 1.0]
        wf = build_wavefunction("svc", states, weights)
        assert math.isclose(wf["purity"], 0.5, rel_tol=1e-9)
        assert wf["is_pure"] is False

    def test_empty_states_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            build_wavefunction("svc", [], [])

    def test_mismatched_lengths_raises(self):
        with pytest.raises(ValueError, match="same length"):
            build_wavefunction("svc", [Eigenstate(name="a")], [1.0, 2.0])

    def test_zero_weights_raises(self):
        with pytest.raises(ValueError, match="all be zero"):
            build_wavefunction("svc", [Eigenstate(name="a")], [0.0])


class TestCollapseWavefunction:
    def test_collapse_reduces_entropy(self):
        states = [
            Eigenstate(name="a", latency_ms=10.0),
            Eigenstate(name="b", latency_ms=20.0),
        ]
        wf = build_wavefunction("svc", states, [1.0, 1.0])
        post = collapse_wavefunction(wf, "a")
        assert post["post_measurement_entropy"] == 0.0
        assert post["disturbance"] == post["pre_measurement_entropy"]

    def test_recommendation_stable(self):
        states = [Eigenstate(name="only", latency_ms=10.0)]
        wf = build_wavefunction("svc", states, [1.0])
        post = collapse_wavefunction(wf, "only")
        assert post["recommendation"] == "stable"

    def test_recommendation_reduce(self):
        states = [
            Eigenstate(name="a", latency_ms=10.0),
            Eigenstate(name="b", latency_ms=20.0),
            Eigenstate(name="c", latency_ms=30.0),
        ]
        wf = build_wavefunction("svc", states, [1.0, 1.0, 1.0])
        post = collapse_wavefunction(wf, "a")
        assert post["recommendation"] == "reduce_superposition"
