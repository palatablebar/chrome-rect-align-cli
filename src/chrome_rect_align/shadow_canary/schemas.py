"""Data contracts for shadow (pre-production canary) recipe trials."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from chrome_rect_align.burn_edge_arbiter.schemas import TankBurnReport
from chrome_rect_align.plating_grad_sched.schemas import RectifierStepUpdate
from chrome_rect_align.rectifier_ckpt_db.schemas import (
    ShadowBatchRecord,
    ShadowCheckpointRecord,
    ShadowTrialRecord,
)
from chrome_rect_align.tank_cell_reducer.schemas import TankCellAccumulator

# Pacing arbiter verdicts.
VERDICT_HOLD = "HOLD"            # not enough evidence yet, keep trialing
VERDICT_PROMOTE = "PROMOTE"      # window satisfied and quality gates pass
VERDICT_ABORT = "ABORT"          # quality gate breached or pacing window exhausted
VERDICT_TRIAL_CLOSED = "CLOSED"  # trial already resolved

# Quality-gate failure reasons.
REASON_BURN_RATE = "burn_quarantine_rate_exceeded"
REASON_PINHOLE_RATE = "pinhole_rate_exceeded"
REASON_TARGET_DRIFT = "target_offset_exceeded"
REASON_WINDOW_EXHAUSTED = "max_steps_or_span_exhausted"
REASON_GATES_PASSED = "shadow_quality_gates_passed"
REASON_TRIAL_CLOSED = "trial_already_resolved"


@dataclass(frozen=True)
class ShadowPacingPolicy:
    """Arbitration window and quality gates bounding a shadow recipe trial."""

    min_steps: int = 4
    max_steps: int = 12
    max_watermark_span_ms: int = 600_000
    max_burn_quarantine_rate: float = 0.08
    max_pinhole_rate: float = 0.12
    max_target_offset_ma: float = 80.0

    def __post_init__(self) -> None:
        if self.min_steps <= 0 or self.max_steps < self.min_steps:
            raise ValueError("require 0 < min_steps <= max_steps")
        if self.max_watermark_span_ms <= 0:
            raise ValueError("max_watermark_span_ms must be positive")
        for name, value in (
            ("max_burn_quarantine_rate", self.max_burn_quarantine_rate),
            ("max_pinhole_rate", self.max_pinhole_rate),
        ):
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be within [0, 1]")
        if self.max_target_offset_ma < 0.0:
            raise ValueError("max_target_offset_ma must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShadowTankDelta:
    """Per-tank computed shadow outputs for one replayed batch."""

    tank_id: str
    delta_accum: TankCellAccumulator
    grad_update: RectifierStepUpdate
    burn_report: TankBurnReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "tank_id": self.tank_id,
            "accumulator": self.delta_accum.to_dict(),
            "gradient": self.grad_update.to_dict(),
            "burn": self.burn_report.to_dict(),
        }


@dataclass(frozen=True)
class ShadowBatchOutcome:
    """Result of replaying one batch through the shadow pipeline."""

    trial_id: str
    seq: int
    commit_key: str
    watermark_ms: int
    idempotent_replay: bool
    batch_count: int
    active_count: int
    tank_deltas: tuple[ShadowTankDelta, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "seq": self.seq,
            "commit_key": self.commit_key,
            "watermark_ms": self.watermark_ms,
            "idempotent_replay": self.idempotent_replay,
            "batch_count": self.batch_count,
            "active_count": self.active_count,
            "tanks": [d.to_dict() for d in self.tank_deltas],
        }


@dataclass(frozen=True)
class ShadowTankMetric:
    """Aggregated quality metric derived from a shadow tank checkpoint."""

    tank_id: str
    active_count: int
    burn_quarantined: int
    pinhole_count: int
    burn_rate: float
    pinhole_rate: float
    mean_target_offset_ma: float
    mean_cd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShadowPacingVerdict:
    """Arbiter decision describing when (and whether) a candidate may go live."""

    trial_id: str
    verdict: str
    reason: str
    observed_steps: int
    watermark_span_ms: int
    min_steps: int
    max_steps: int
    metrics: tuple[ShadowTankMetric, ...]
    gates: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "verdict": self.verdict,
            "reason": self.reason,
            "observed_steps": self.observed_steps,
            "watermark_span_ms": self.watermark_span_ms,
            "min_steps": self.min_steps,
            "max_steps": self.max_steps,
            "gates": dict(self.gates),
            "metrics": [m.to_dict() for m in self.metrics],
        }


@dataclass(frozen=True)
class ShadowTrialSnapshot:
    """Full restart-safe evidence bundle for one shadow trial."""

    trial: ShadowTrialRecord
    batches: tuple[ShadowBatchRecord, ...]
    checkpoints: tuple[ShadowCheckpointRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial": self.trial.to_dict(),
            "batches": [b.to_dict() for b in self.batches],
            "checkpoints": [c.to_dict() for c in self.checkpoints],
        }
