"""Data models for Quantum."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List


@dataclass
class Service:
    """Represents a service in the distributed system."""
    id: str
    name: str = ""
    metadata: Dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.name:
            self.name = self.id


@dataclass
class Eigenstate:
    """A possible state of a service."""
    name: str
    latency_ms: float = 0.0
    error_rate: float = 0.0
    throughput_rps: float = 0.0


@dataclass
class Span:
    """A span in a distributed trace."""
    service: str
    operation: str = ""
    duration_ms: float = 0.0
    tags: Dict[str, str] = field(default_factory=dict)


@dataclass
class Trace:
    """A distributed trace."""
    id: str
    spans: List[Span] = field(default_factory=list)
    throughput_ratio: float = 1.0
    tags: List[str] = field(default_factory=list)


@dataclass
class ObservationWindow:
    """A window of observations for a service."""
    service_id: str
    condition: str  # e.g. 'high_load', 'low_load'
    timestamps: List[float] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)


@dataclass
class NodeState:
    """State of a node at a point in time."""
    node_id: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    values: Dict[str, float] = field(default_factory=dict)
    events: List[str] = field(default_factory=list)
