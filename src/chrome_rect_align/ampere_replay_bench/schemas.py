"""Data contracts for parity verification, fault replay, and O(N) benchmarking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModeSnapshot:
    """Numeric alignment summary captured for one execution mode."""

    mode: str
    active_count: int
    mean_cd: float
    std_cd: float
    clipped_grad: float
    burn_weight_sum: float
    digest: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParityCheckReport:
    """Five-mode (single/micro/full/shuffled/sharded) numerical equivalence report."""

    tank_id: str
    passed: bool
    max_delta: float
    tolerance: float
    snapshots: tuple[ModeSnapshot, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tank_id": self.tank_id,
            "passed": self.passed,
            "max_delta": self.max_delta,
            "tolerance": self.tolerance,
            "modes": [snap.to_dict() for snap in self.snapshots],
        }


@dataclass(frozen=True)
class FaultCheckResult:
    """Single fault-replay scenario assertion outcome."""

    name: str
    passed: bool
    detail: str
    metric: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FaultReplayReport:
    """Aggregate result of deterministic fault and rollback replay verification."""

    all_passed: bool
    checks: tuple[FaultCheckResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "passed_count": sum(1 for c in self.checks if c.passed),
            "total_count": len(self.checks),
            "checks": [c.to_dict() for c in self.checks],
        }


@dataclass(frozen=True)
class BenchReport:
    """Throughput, P95 latency, and tracemalloc O(N) memory benchmark report."""

    items: int
    batches: int
    tanks: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_latency_ms: float
    peak_memory_kb: float
    bytes_per_item: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "batches": self.batches,
            "tanks": self.tanks,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 3),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "bytes_per_item": round(self.bytes_per_item, 2),
        }


@dataclass(frozen=True)
class ShadowBenchReport:
    """Latency/memory comparison between the production path and shadow replay."""

    items: int
    batches: int
    tanks: int
    production_p95_latency_ms: float
    shadow_p95_latency_ms: float
    latency_ratio_shadow_over_prod: float
    peak_memory_kb: float
    shadow_bytes_per_item: float
    production_state_version_unchanged: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "batches": self.batches,
            "tanks": self.tanks,
            "production_p95_latency_ms": round(self.production_p95_latency_ms, 3),
            "shadow_p95_latency_ms": round(self.shadow_p95_latency_ms, 3),
            "latency_ratio_shadow_over_prod": round(self.latency_ratio_shadow_over_prod, 3),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "shadow_bytes_per_item": round(self.shadow_bytes_per_item, 2),
            "production_state_version_unchanged": self.production_state_version_unchanged,
        }
