import math

import pytest

from quantum.models import Span, Trace
from quantum.tunneling import (
    classify_tunnel,
    find_tunneling_paths,
    is_allowed_edge,
    shortest_path_length,
    tunneling_probability,
)


class TestTunnelingProbability:
    def test_classically_allowed(self):
        assert tunneling_probability(1.0, 2.0, 1.5) == 1.0

    def test_classically_forbidden(self):
        prob = tunneling_probability(2.0, 1.0, 1.0)
        assert 0.0 < prob < 1.0

    def test_zero_width(self):
        prob = tunneling_probability(2.0, 0.0, 1.0)
        assert prob == 1.0

    def test_high_barrier_low_energy(self):
        prob = tunneling_probability(100.0, 5.0, 1.0)
        assert prob < 0.01

    def test_equal_energy_and_height(self):
        prob = tunneling_probability(5.0, 3.0, 5.0)
        assert prob == 1.0


class TestShortestPathLength:
    def test_same_node(self):
        topo = {"a": ["b"]}
        assert shortest_path_length("a", "a", topo) == 0

    def test_direct_edge(self):
        topo = {"a": ["b"], "b": []}
        assert shortest_path_length("a", "b", topo) == 1

    def test_indirect_path(self):
        topo = {"a": ["b"], "b": ["c"], "c": []}
        assert shortest_path_length("a", "c", topo) == 2

    def test_no_path(self):
        topo = {"a": [], "b": []}
        assert shortest_path_length("a", "b", topo) == 0

    def test_cycle(self):
        topo = {"a": ["b"], "b": ["a"]}
        assert shortest_path_length("a", "b", topo) == 1


class TestIsAllowedEdge:
    def test_allowed(self):
        topo = {"a": ["b"]}
        assert is_allowed_edge("a", "b", topo) is True

    def test_not_allowed(self):
        topo = {"a": ["b"]}
        assert is_allowed_edge("b", "a", topo) is False

    def test_missing_src(self):
        topo = {"a": ["b"]}
        assert is_allowed_edge("c", "a", topo) is False


class TestClassifyTunnel:
    def test_cdn(self):
        trace = Trace(id="t", tags=["cdn"])
        assert classify_tunnel("a", "b", trace) == "cdn_edge_rewrite"

    def test_cache(self):
        trace = Trace(id="t", tags=["cache"])
        assert classify_tunnel("a", "b", trace) == "cache_hit_bypass"

    def test_stale_route(self):
        trace = Trace(id="t", tags=["stale_route_table"])
        assert classify_tunnel("a", "b", trace) == "stale_service_mesh_route"

    def test_direct_db(self):
        trace = Trace(id="t", tags=["direct_db"])
        assert classify_tunnel("a", "b", trace) == "direct_database_connection"

    def test_unknown(self):
        trace = Trace(id="t", tags=[])
        assert classify_tunnel("a", "b", trace) == "unknown_barrier_penetration"

    def test_case_insensitive(self):
        trace = Trace(id="t", tags=["CDN"])
        assert classify_tunnel("a", "b", trace) == "cdn_edge_rewrite"


class TestFindTunnelingPaths:
    def test_no_tunnels(self):
        topo = {"a": ["b"], "b": ["c"], "c": []}
        traces = [
            Trace(id="t1", spans=[Span(service="a"), Span(service="b"), Span(service="c")]),
        ]
        result = find_tunneling_paths(traces, topo)
        assert result == []

    def test_single_tunnel(self):
        topo = {"a": ["b"], "b": ["c"], "c": []}
        traces = [
            Trace(id="t1", spans=[Span(service="a"), Span(service="c")], tags=["cache"]),
        ]
        result = find_tunneling_paths(traces, topo)
        assert len(result) == 1
        assert result[0]["tunnel"] == ("a", "c")
        assert result[0]["mechanism"] == "cache_hit_bypass"

    def test_multiple_tunnels_same_trace(self):
        topo = {"a": ["b"], "b": ["c"], "c": ["d"], "d": []}
        traces = [
            Trace(
                id="t1",
                spans=[Span(service="a"), Span(service="c"), Span(service="d")],
                tags=["stale_route_table"],
            ),
        ]
        result = find_tunneling_paths(traces, topo)
        # (a,c) is a tunnel (should go a->b->c), (c,d) is allowed
        assert len(result) == 1
        assert result[0]["tunnel"] == ("a", "c")

    def test_severity_critical(self):
        topo = {"a": ["b"], "b": ["c"], "c": []}
        traces = [
            Trace(
                id="t1",
                spans=[Span(service="a"), Span(service="c")],
                throughput_ratio=5.0,
                tags=["direct_db"],
            ),
        ]
        result = find_tunneling_paths(traces, topo)
        assert result[0]["severity"] == "critical"

    def test_empty_trace_log(self):
        topo = {"a": ["b"]}
        assert find_tunneling_paths([], topo) == []

    def test_trace_single_span(self):
        topo = {"a": ["b"]}
        traces = [Trace(id="t1", spans=[Span(service="a")])]
        assert find_tunneling_paths(traces, topo) == []
