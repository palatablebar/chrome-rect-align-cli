"""Public facade for five-mode numerical parity, fault replay, and O(N) benchmarks."""

from .facade import (
    AmpereReplayBench,
    generate_synthetic_jigs,
    run_fault_replay,
    run_memory_latency_bench,
    run_shadow_canary_bench,
    verify_five_mode_parity,
)
from .schemas import (
    BenchReport,
    FaultCheckResult,
    FaultReplayReport,
    ModeSnapshot,
    ParityCheckReport,
    ShadowBenchReport,
)

__all__ = [
    "ModeSnapshot",
    "ParityCheckReport",
    "FaultCheckResult",
    "FaultReplayReport",
    "BenchReport",
    "ShadowBenchReport",
    "AmpereReplayBench",
    "generate_synthetic_jigs",
    "verify_five_mode_parity",
    "run_fault_replay",
    "run_memory_latency_bench",
    "run_shadow_canary_bench",
]
