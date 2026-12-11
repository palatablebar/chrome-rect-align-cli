"""Public facade for shadow (pre-production canary) recipe trial evaluation."""

from .facade import ShadowCanaryEngine, arbitrate_trial, build_tank_metric
from .schemas import (
    REASON_BURN_RATE,
    REASON_GATES_PASSED,
    REASON_PINHOLE_RATE,
    REASON_TARGET_DRIFT,
    REASON_TRIAL_CLOSED,
    REASON_WINDOW_EXHAUSTED,
    VERDICT_ABORT,
    VERDICT_HOLD,
    VERDICT_PROMOTE,
    VERDICT_TRIAL_CLOSED,
    ShadowBatchOutcome,
    ShadowPacingPolicy,
    ShadowPacingVerdict,
    ShadowTankDelta,
    ShadowTankMetric,
    ShadowTrialSnapshot,
)

__all__ = [
    "ShadowPacingPolicy",
    "ShadowTankDelta",
    "ShadowBatchOutcome",
    "ShadowTankMetric",
    "ShadowPacingVerdict",
    "ShadowTrialSnapshot",
    "ShadowCanaryEngine",
    "arbitrate_trial",
    "build_tank_metric",
    "VERDICT_HOLD",
    "VERDICT_PROMOTE",
    "VERDICT_ABORT",
    "VERDICT_TRIAL_CLOSED",
    "REASON_BURN_RATE",
    "REASON_PINHOLE_RATE",
    "REASON_TARGET_DRIFT",
    "REASON_WINDOW_EXHAUSTED",
    "REASON_GATES_PASSED",
    "REASON_TRIAL_CLOSED",
]
