import math

import pytest

from quantum.disturbance import measure_disturbance
from quantum.models import Service


class TestMeasureDisturbance:
    def test_basic_structure(self):
        service = Service(id="svc-1", name="Service 1")
        observables = {
            "cpu": [10.0, 12.0, 11.0],
            "memory": [256.0, 260.0, 258.0],
        }
        result = measure_disturbance(service, observables)
        assert result["service"] == "Service 1"
        assert "disturbance_matrix" in result
        assert "uncertainty_products" in result
        assert "most_disturbed" in result
        assert "recommendation" in result

    def test_empty_observables(self):
        service = Service(id="svc", name="svc")
        result = measure_disturbance(service, {})
        assert result["disturbance_matrix"] == {}
        assert result["uncertainty_products"] == []
        assert result["most_disturbed"] == 0.0
        assert result["recommendation"] == "optimal"

    def test_self_disturbance_excluded(self):
        service = Service(id="svc", name="svc")
        observables = {"cpu": [10.0], "memory": [20.0]}
        result = measure_disturbance(service, observables)
        assert "cpu" not in result["disturbance_matrix"].get("cpu", {})
        assert "memory" in result["disturbance_matrix"]["cpu"]

    def test_recommendation_optimal(self):
        service = Service(id="svc", name="svc")
        # Identical means produce zero disturbance
        observables = {"a": [10.0, 10.0, 10.0], "b": [10.0, 10.0, 10.0]}
        result = measure_disturbance(service, observables)
        assert result["recommendation"] == "optimal"

    def test_recommendation_increase_interval(self):
        service = Service(id="svc", name="svc")
        observables = {"a": [100.0, 200.0], "b": [1.0, 1000.0]}
        result = measure_disturbance(service, observables)
        # The large relative difference should trigger violation
        assert result["recommendation"] == "increase_probe_interval"

    def test_uncertainty_products_structure(self):
        service = Service(id="svc", name="svc")
        observables = {"a": [10.0], "b": [20.0], "c": [30.0]}
        result = measure_disturbance(service, observables)
        products = result["uncertainty_products"]
        assert len(products) == 3  # C(3,2) = 3
        for p in products:
            assert "pair" in p
            assert "product" in p
            assert "violates_classical" in p

    def test_probe_interval_passed_through(self):
        service = Service(id="svc", name="svc")
        observables = {"a": [1.0]}
        result = measure_disturbance(service, observables, probe_interval_ms=5000)
        assert result["probe_interval_ms"] == 5000
