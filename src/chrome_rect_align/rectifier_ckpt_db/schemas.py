"""Data contracts and errors for SQLite WAL rectifier checkpoint persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from chrome_rect_align.tank_cell_reducer.schemas import TankCellAccumulator


class CheckpointStoreError(Exception):
    """Base error for rectifier checkpoint database operations."""


class OptimisticLockError(CheckpointStoreError):
    """Raised when expected_state_version does not match the persisted checkpoint."""


class CommitConflictError(CheckpointStoreError):
    """Raised when a commit_key is replayed with a conflicting payload digest."""


class RuleVersionNotFoundError(CheckpointStoreError):
    """Raised when switching or rolling back to an unknown rule_version."""


class RuleVersionConflictError(CheckpointStoreError):
    """Raised when re-publishing an existing rule_version with different content."""


class ShadowTrialConflictError(CheckpointStoreError):
    """Raised when a shadow trial operation conflicts with persisted trial state."""


class CommitNotFoundError(CheckpointStoreError):
    """Raised when retracting an unknown or already-retracted commit_key."""


@dataclass(frozen=True)
class BathRuleVersion:
    """Persisted chromic-acid plating bath formula version record."""

    rule_version: int
    target_cd_ma: float
    max_cd_delta: float
    burn_threshold: float
    max_grad_norm: float
    learning_rate: float
    status: str
    created_at_ms: int
    note: str = ""
    content_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class JigCommitRecord:
    """Idempotent ledger entry for one committed jig batch."""

    commit_key: str
    tank_id: str
    rule_version: int
    watermark_ms: int
    sample_count: int
    active_count: int
    payload_digest: str
    status: str
    retracted: bool
    committed_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TankCheckpointRecord:
    """Version-isolated persisted tank checkpoint including serialized Decimal accumulator."""

    tank_id: str
    rule_version: int
    state_version: int
    watermark_ms: int
    active_count: int
    masked_count: int
    mean_cd: str
    std_cd: str
    grad_norm: str
    burn_quarantined: int
    accumulator: TankCellAccumulator
    updated_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("accumulator", None)
        return data


@dataclass(frozen=True)
class CommitOutcome:
    """Result of an atomic idempotent tank checkpoint commit."""

    commit_key: str
    idempotent_replay: bool
    checkpoint: TankCheckpointRecord


@dataclass(frozen=True)
class RollbackOutcome:
    """Result of activating or rolling back bath_rule_versions."""

    previous_version: int
    active_version: int
    active_rule: BathRuleVersion
    isolated_checkpoint_count: int


@dataclass(frozen=True)
class RuleRegistrationOutcome:
    """Result of an idempotent bath rule version publish."""

    rule_version: int
    created: bool
    idempotent_replay: bool
    rule: BathRuleVersion


@dataclass(frozen=True)
class ShadowTrialRecord:
    """Persisted lifecycle state of one shadow (pre-production canary) recipe trial."""

    trial_id: str
    candidate_version: int
    baseline_version: int
    status: str
    min_steps: int
    max_steps: int
    max_watermark_span_ms: int
    created_at_ms: int
    updated_at_ms: int
    decision: str = ""
    decision_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShadowBatchRecord:
    """Idempotent ledger row for one replayed batch inside a shadow trial."""

    seq: int
    trial_id: str
    commit_key: str
    candidate_version: int
    watermark_ms: int
    payload_digest: str
    batch_count: int
    active_count: int
    replay_status: str
    committed_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShadowCheckpointRecord:
    """Shadow-only tank checkpoint; never read by the production rectifier path."""

    trial_id: str
    tank_id: str
    candidate_version: int
    state_version: int
    watermark_ms: int
    active_count: int
    masked_count: int
    mean_cd: str
    std_cd: str
    grad_norm: str
    burn_quarantined: int
    pinhole_count: int
    accumulator: TankCellAccumulator
    updated_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("accumulator", None)
        return data


@dataclass(frozen=True)
class ShadowCommitOutcome:
    """Result of an idempotent shadow batch replay."""

    trial_id: str
    commit_key: str
    seq: int
    idempotent_replay: bool
    checkpoints: tuple[ShadowCheckpointRecord, ...]
