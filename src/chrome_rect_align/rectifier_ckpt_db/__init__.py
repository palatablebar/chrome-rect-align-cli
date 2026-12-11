"""Public facade for SQLite WAL rectifier rule-version and checkpoint persistence."""

from .facade import RectifierCheckpointStore, compute_rule_content_digest
from .schemas import (
    BathRuleVersion,
    CheckpointStoreError,
    CommitConflictError,
    CommitNotFoundError,
    CommitOutcome,
    JigCommitRecord,
    OptimisticLockError,
    RollbackOutcome,
    RuleRegistrationOutcome,
    RuleVersionConflictError,
    RuleVersionNotFoundError,
    ShadowBatchRecord,
    ShadowCheckpointRecord,
    ShadowCommitOutcome,
    ShadowTrialConflictError,
    ShadowTrialRecord,
    TankCheckpointRecord,
)

__all__ = [
    "CheckpointStoreError",
    "OptimisticLockError",
    "CommitConflictError",
    "RuleVersionNotFoundError",
    "RuleVersionConflictError",
    "ShadowTrialConflictError",
    "CommitNotFoundError",
    "BathRuleVersion",
    "JigCommitRecord",
    "TankCheckpointRecord",
    "CommitOutcome",
    "RollbackOutcome",
    "RuleRegistrationOutcome",
    "ShadowTrialRecord",
    "ShadowBatchRecord",
    "ShadowCheckpointRecord",
    "ShadowCommitOutcome",
    "RectifierCheckpointStore",
    "compute_rule_content_digest",
]
