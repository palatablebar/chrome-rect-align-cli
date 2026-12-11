"""Synthetic hard-chrome plating generator, five-mode parity verifier, and benchmark."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from collections.abc import Sequence

from chrome_rect_align.anode_jig_loader import (
    SENTINEL_MISSING_CD, JigCurrentSample, LoaderPolicy, ingest_jig_samples, iter_bounded_chunks,
)
from chrome_rect_align.bath_ampere_norm import BathNormRule, normalize_tank_samples
from chrome_rect_align.burn_edge_arbiter import BurnArbiterPolicy, compute_stable_risk_weights, evaluate_tank_burn_risk
from chrome_rect_align.plating_grad_sched import (
    GradSchedConfig, PlatingGradScheduler, accumulate_micro_batch, commit_gradient_step,
    empty_grad_accumulator, merge_grad_accumulators,
)
from chrome_rect_align.rectifier_ckpt_db import (
    OptimisticLockError, RectifierCheckpointStore, RuleVersionConflictError,
    ShadowTrialConflictError,
)
from chrome_rect_align.shadow_canary import (
    ShadowCanaryEngine,
    ShadowPacingPolicy,
    VERDICT_HOLD,
    VERDICT_PROMOTE,
)
from chrome_rect_align.tank_cell_reducer import (
    empty_accumulator, merge_accumulators, reduce_shard, summarize_accumulator, to_baseline_stats,
)

from .schemas import BenchReport, FaultCheckResult, FaultReplayReport, ModeSnapshot, ParityCheckReport, ShadowBenchReport


def generate_synthetic_jigs(
    num_items: int = 48, num_tanks: int = 2, watermark_ms: int = 1_700_000_100_000,
    include_faults: bool = True, seed: int = 9913, baseline_cd_ma: float = 100_000_000.0,
) -> list[JigCurrentSample]:
    """Generate realistic high-baseline chromic-acid plating jig samples."""
    rng, shards = random.Random(seed), ("SHARD-A", "SHARD-B", "SHARD-C")
    samples: list[JigCurrentSample] = []
    for idx in range(num_items):
        ts_ms = watermark_ms - (num_items - idx) * 25
        cd_val: float | None = baseline_cd_ma + round(rng.uniform(-12.5, 12.5), 4)
        temp_c = round(55.0 + rng.uniform(-1.6, 1.6), 3)
        is_dummy, active_mask = False, True
        if include_faults and idx % 17 == 15:
            cd_val, temp_c = baseline_cd_ma + 260.0, 61.5
        elif include_faults and idx % 13 == 11:
            is_dummy, cd_val = True, 0.0
        elif include_faults and idx % 19 == 17:
            active_mask, cd_val = False, SENTINEL_MISSING_CD
        elif include_faults and idx % 23 == 21:
            ts_ms = watermark_ms + 5_000
        samples.append(
            JigCurrentSample(
                f"TANK-CR{(idx % max(1, num_tanks)) + 1:02d}", shards[idx % len(shards)],
                f"JIG-{(idx % 16) + 1:03d}", idx, ts_ms, cd_val, temp_c,
                round(rng.uniform(0.8, 2.4), 3), is_dummy, active_mask,
            )
        )
    return samples


def _eval_mode(
    mode: str, tank_id: str, chunks: Sequence[Sequence[JigCurrentSample]],
    watermark_ms: int, rule_version: int, target_cd_ma: float,
) -> ModeSnapshot:
    policy = LoaderPolicy(watermark_ms=watermark_ms)
    norm_rule = BathNormRule(rule_version=rule_version, target_cd_ma=target_cd_ma)
    grad_cfg = GradSchedConfig(rule_version=rule_version, target_cd_ma=target_cd_ma)
    burn_policy = BurnArbiterPolicy(rule_version=rule_version)
    acc = empty_accumulator(tank_id, rule_version)
    grad_acc = empty_grad_accumulator(tank_id, rule_version)
    all_sanitized = []
    for chunk in chunks:
        part = ingest_jig_samples(chunk, policy)
        tank_samples = [s for s in part.all_in_window if s.tank_id == tank_id]
        all_sanitized.extend(tank_samples)
        acc = merge_accumulators(acc, reduce_shard(tank_id, tank_samples, rule_version))
        part_grad = accumulate_micro_batch(empty_grad_accumulator(tank_id, rule_version), tank_samples, grad_cfg)
        grad_acc = merge_grad_accumulators(grad_acc, part_grad)
    summary = summarize_accumulator(acc)
    step = commit_gradient_step(grad_acc, grad_cfg, step_index=0)
    norm_batch = normalize_tank_samples(tank_id, all_sanitized, norm_rule, precomputed_stats=to_baseline_stats(acc))
    burn_report = evaluate_tank_burn_risk(norm_batch, summary, burn_policy)
    return ModeSnapshot(
        mode, summary.active_count, summary.mean_cd, summary.std_cd,
        step.clipped_grad, burn_report.weight_sum, summary.digest,
    )


def verify_five_mode_parity(
    samples: Sequence[JigCurrentSample], watermark_ms: int, rule_version: int = 1,
    micro_batch_size: int = 5, seed: int = 9913, tolerance: float = 1e-12,
    target_cd_ma: float = 100_000_000.0,
) -> ParityCheckReport:
    """Verify single, micro-batch, full-batch, shuffled, and sharded equivalence."""
    tank_id = sorted({s.tank_id for s in samples})[0] if samples else "TANK-CR01"
    tank_raw = [s for s in samples if s.tank_id == tank_id]
    shuffled = list(tank_raw)
    random.Random(seed + 7).shuffle(shuffled)
    by_shard: dict[str, list[JigCurrentSample]] = {}
    for item in tank_raw:
        by_shard.setdefault(item.shard_id, []).append(item)

    mode_inputs = (
        ("single", [[item] for item in tank_raw]),
        ("micro", [tank_raw[i : i + micro_batch_size] for i in range(0, len(tank_raw), max(1, micro_batch_size))]),
        ("full", [tank_raw]),
        ("shuffled", [shuffled]),
        ("sharded", [by_shard[k] for k in sorted(by_shard)]),
    )
    snapshots = tuple(
        _eval_mode(m, tank_id, chunks, watermark_ms, rule_version, target_cd_ma)
        for m, chunks in mode_inputs
    )
    ref, max_delta, digests_match = snapshots[0], 0.0, True
    for snap in snapshots[1:]:
        max_delta = max(
            max_delta, abs(snap.mean_cd - ref.mean_cd), abs(snap.std_cd - ref.std_cd),
            abs(snap.clipped_grad - ref.clipped_grad), abs(snap.burn_weight_sum - ref.burn_weight_sum),
        )
        if snap.digest != ref.digest or snap.active_count != ref.active_count:
            digests_match = False
    return ParityCheckReport(tank_id, max_delta <= tolerance and digests_match, max_delta, tolerance, snapshots)


def run_fault_replay(seed: int = 9913) -> FaultReplayReport:
    """Execute deterministic parity, cancellation, mask, watermark, lock, and rollback checks."""
    wm = 1_700_000_100_000
    samples = generate_synthetic_jigs(num_items=36, num_tanks=1, watermark_ms=wm, seed=seed)
    parity = verify_five_mode_parity(samples, watermark_ms=wm, seed=seed)
    hi_samples = [JigCurrentSample("TANK-CR01", "S1", f"J{i}", i, wm - 10, 1e8 + v, 55.0) for i, v in enumerate((0.1, 0.2, 0.3, 0.4))]
    hi_part = ingest_jig_samples(hi_samples, LoaderPolicy(watermark_ms=wm))
    hi_sum = summarize_accumulator(reduce_shard("TANK-CR01", hi_part.all_in_window, 1))
    std_err = abs(hi_sum.std_cd - math.sqrt(0.0125))

    padded = hi_samples + [
        JigCurrentSample("TANK-CR01", "S1", "DUMMY", 99, wm - 5, 999999.0, 99.0, is_dummy_cathode=True),
        JigCurrentSample("TANK-CR01", "S1", "OFF", 100, wm - 5, float("nan"), 55.0, active_mask=False),
    ]
    pad_sum = summarize_accumulator(reduce_shard("TANK-CR01", ingest_jig_samples(padded, LoaderPolicy(wm)).all_in_window, 1))
    pad_delta = abs(pad_sum.mean_cd - hi_sum.mean_cd) + abs(pad_sum.std_cd - hi_sum.std_cd)
    fut_part = ingest_jig_samples(samples, LoaderPolicy(watermark_ms=wm))
    ext_w = compute_stable_risk_weights([1200.0, -1200.0, 0.0])
    ext_err = abs(math.fsum(ext_w) - 1.0)

    checks: list[FaultCheckResult] = [
        FaultCheckResult("five_mode_parity", parity.passed, f"max_delta={parity.max_delta:.3e}", parity.max_delta),
        FaultCheckResult("high_baseline_cancellation", std_err < 1e-12, f"std_err={std_err:.3e}", std_err),
        FaultCheckResult("padding_mask_isolation", pad_delta == 0.0 and pad_sum.active_count == hi_sum.active_count, f"pad_delta={pad_delta:.3e}", pad_delta),
        FaultCheckResult("causal_watermark_fence", len(fut_part.future_quarantined) > 0 and all(s.sample_ts_ms <= wm for s in fut_part.all_in_window), f"future_quarantined={len(fut_part.future_quarantined)}", float(len(fut_part.future_quarantined))),
        FaultCheckResult("extreme_burn_weights", all(math.isfinite(w) and w >= 0.0 for w in ext_w) and ext_err < 1e-12, f"weight_sum_err={ext_err:.3e}", ext_err),
    ]

    store = RectifierCheckpointStore(":memory:")
    try:
        rule1 = store.get_active_rule()
        acc1 = reduce_shard("TANK-CR01", hi_part.all_in_window, 1)
        sched = PlatingGradScheduler(GradSchedConfig(1, rule1.target_cd_ma))
        sched.accumulate("TANK-CR01", hi_part.all_in_window)
        step1 = sched.commit("TANK-CR01")
        burn1 = evaluate_tank_burn_risk(
            normalize_tank_samples("TANK-CR01", hi_part.all_in_window, BathNormRule(1, rule1.target_cd_ma)),
            summarize_accumulator(acc1), BurnArbiterPolicy(1),
        )
        kw = dict(tank_id="TANK-CR01", rule_version=1, watermark_ms=wm, sample_count=len(hi_samples),
                  payload_digest=hi_part.payload_digest, delta_accum=acc1, grad_update=step1, burn_report=burn1)
        first = store.commit_tank_batch(commit_key="replay-k1", expected_state_version=0, **kw)
        dup = store.commit_tank_batch(commit_key="replay-k1", **kw)
        lock_rejected = False
        try:
            store.commit_tank_batch(commit_key="replay-k2", expected_state_version=0, **kw)
        except OptimisticLockError:
            lock_rejected = True
        checks.append(FaultCheckResult("idempotent_and_optimistic_lock", not first.idempotent_replay and dup.idempotent_replay and lock_rejected, f"dup_replay={dup.idempotent_replay},lock_rejected={lock_rejected}"))

        retracted = store.retract_commit("replay-k1")
        store.register_rule_version(rule_version=2, target_cd_ma=100_000_010.0, max_cd_delta=40.0, burn_threshold=2.8, max_grad_norm=1.5, learning_rate=0.2)
        sched.accumulate("TANK-CR01", hi_part.all_in_window)
        isolated_grads = sched.switch_config(GradSchedConfig(2, 100_000_010.0))
        # Rule-version switch must restart the per-tank step clock, not inherit
        # the previous recipe's cosine-decay progress.
        sched.accumulate("TANK-CR01", hi_part.all_in_window)
        fresh_step = sched.commit("TANK-CR01")
        rb = store.rollback_rule_version(1)
        checks.append(FaultCheckResult("retraction_and_rollback_isolation", retracted.active_count == 0 and isolated_grads == 1 and rb.active_version == 1, f"retracted_active={retracted.active_count},isolated_grads={isolated_grads}"))
        checks.append(FaultCheckResult("rule_switch_resets_grad_rhythm", fresh_step.step_index == 0, f"fresh_step_index={fresh_step.step_index}", float(fresh_step.step_index)))

        # ---- Phase-2 Hook B: shadow canary publish, replay, and arbitration ----
        rule_publish_rejected = False
        reg_first = store.register_rule_version_idempotent(
            rule_version=9, target_cd_ma=100_000_030.0, max_cd_delta=42.0, burn_threshold=3.0,
            max_grad_norm=1.8, learning_rate=0.22, activate=False, shadow=True,
        )
        reg_second = store.register_rule_version_idempotent(
            rule_version=9, target_cd_ma=100_000_030.0, max_cd_delta=42.0, burn_threshold=3.0,
            max_grad_norm=1.8, learning_rate=0.22, activate=False, shadow=True,
        )
        try:
            store.register_rule_version_idempotent(
                rule_version=9, target_cd_ma=100_000_099.0, max_cd_delta=42.0, burn_threshold=3.0,
                max_grad_norm=1.8, learning_rate=0.22, activate=False, shadow=True,
            )
        except RuleVersionConflictError:
            rule_publish_rejected = True
        checks.append(FaultCheckResult(
            "rule_republish_idempotent_and_drift_rejected",
            reg_first.created and reg_second.idempotent_replay and rule_publish_rejected
            and store.get_active_rule().rule_version == 1,
            f"created={reg_first.created},replay={reg_second.idempotent_replay},rejected={rule_publish_rejected}",
        ))

        engine = ShadowCanaryEngine(store)
        pacing = ShadowPacingPolicy(min_steps=2, max_steps=4, max_watermark_span_ms=10**12)
        engine.start_trial(trial_id="fault-shadow", candidate_version=9, policy=pacing)

        def _clean_batch(seq: int) -> list[JigCurrentSample]:
            rng = random.Random(seed + 100 + seq)
            return [
                JigCurrentSample(
                    "TANK-CR01", "S1", f"SJ{seq}-{i}", i, wm + seq * 1000 - 5,
                    100_000_030.0 + rng.uniform(-2.0, 2.0), 55.0 + rng.uniform(-0.4, 0.4),
                )
                for i in range(8)
            ]

        prod_ckpt_before = store.get_checkpoint("TANK-CR01", 1)
        assert prod_ckpt_before is not None
        prod_state_before = prod_ckpt_before.state_version
        batch_a = _clean_batch(1)
        r1 = engine.replay_batch(trial_id="fault-shadow", samples=batch_a, watermark_ms=wm + 1000, commit_key="sh-k1")
        r1_dup = engine.replay_batch(trial_id="fault-shadow", samples=batch_a, watermark_ms=wm + 1000, commit_key="sh-k1")
        batch_b = _clean_batch(2)
        shuffled_b = list(batch_b)
        random.Random(seed + 5).shuffle(shuffled_b)
        r2 = engine.replay_batch(trial_id="fault-shadow", samples=shuffled_b, watermark_ms=wm + 2000, commit_key="sh-k2")
        hold_verdict = engine.get_pacing_verdict(
            "fault-shadow", ShadowPacingPolicy(min_steps=3, max_steps=4, max_watermark_span_ms=10**12)
        )
        verdict = engine.get_pacing_verdict("fault-shadow")
        prod_ckpt_after = store.get_checkpoint("TANK-CR01", 1)
        assert prod_ckpt_after is not None
        shadow_sig = sorted(
            (c.tank_id, c.mean_cd, c.std_cd, c.state_version, c.accumulator.to_dict()["sum_dx_cd"])
            for c in store.list_shadow_checkpoints("fault-shadow")
        )
        # Re-derive the same shadow checkpoint by replaying batches in canonical order.
        canonical_engine = ShadowCanaryEngine(RectifierCheckpointStore(":memory:"))
        try:
            canonical_engine.store.register_rule_version_idempotent(
                rule_version=9, target_cd_ma=100_000_030.0, max_cd_delta=42.0, burn_threshold=3.0,
                max_grad_norm=1.8, learning_rate=0.22, activate=False, shadow=True,
            )
            canonical_engine.start_trial(
                trial_id="canon", candidate_version=9,
                policy=ShadowPacingPolicy(min_steps=2, max_steps=4, max_watermark_span_ms=10**12),
            )
            canonical_engine.replay_batch(trial_id="canon", samples=batch_a, watermark_ms=wm + 1000, commit_key="c1")
            canonical_engine.replay_batch(trial_id="canon", samples=batch_b, watermark_ms=wm + 2000, commit_key="c2")
            canonical_sig = sorted(
                (c.tank_id, c.mean_cd, c.std_cd, c.state_version, c.accumulator.to_dict()["sum_dx_cd"])
                for c in canonical_engine.store.list_shadow_checkpoints("canon")
            )
        finally:
            canonical_engine.close()

        checks.append(FaultCheckResult(
            "shadow_replay_idempotent_and_order_invariant",
            (not r1.idempotent_replay) and r1_dup.idempotent_replay and r1_dup.seq == r1.seq
            and shadow_sig == canonical_sig,
            f"dup={r1_dup.idempotent_replay},order_invariant={shadow_sig == canonical_sig}",
        ))
        checks.append(FaultCheckResult(
            "shadow_trial_never_touches_production",
            prod_ckpt_after.state_version == prod_state_before
            and store.get_active_rule().rule_version == 1
            and len(store.list_checkpoints(9)) == 0,
            f"prod_state={prod_ckpt_after.state_version},shadow_prod_ckpts={len(store.list_checkpoints(9))}",
        ))
        checks.append(FaultCheckResult(
            "shadow_pacing_hold_then_promote",
            hold_verdict.verdict == VERDICT_HOLD and verdict.verdict == VERDICT_PROMOTE,
            f"hold={hold_verdict.verdict},final={verdict.verdict},steps={verdict.observed_steps}",
            float(verdict.observed_steps),
        ))
        promotion = engine.promote("fault-shadow")
        evidence = engine.evidence_digest(engine.get_trial_snapshot("fault-shadow"))
        promote_blocked = False
        try:
            engine.replay_batch(trial_id="fault-shadow", samples=batch_b, watermark_ms=wm + 3000, commit_key="sh-k3")
        except ShadowTrialConflictError:
            promote_blocked = True
        checks.append(FaultCheckResult(
            "shadow_promotion_atomic_and_evidence_retained",
            promotion["active_version"] == 9 and store.get_active_rule().rule_version == 9
            and promote_blocked and len(evidence) == 24,
            f"active={promotion['active_version']},closed_guard={promote_blocked},digest={evidence}",
        ))
    finally:
        store.close()
    return FaultReplayReport(all(c.passed for c in checks), tuple(checks))


def run_memory_latency_bench(
    items: int = 400, batches: int = 4, tanks: int = 2, seed: int = 9913
) -> BenchReport:
    """Measure streaming throughput, P95 latency, and tracemalloc O(N) peak memory."""
    wm, per_batch = 1_700_000_100_000, max(1, items // max(1, batches))
    batch_latencies_ms: list[float] = []
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        policy, norm_rule = LoaderPolicy(wm), BathNormRule(1, 100_000_000.0)
        grad_cfg, burn_policy = GradSchedConfig(1, 100_000_000.0), BurnArbiterPolicy(1)
        tanks_acc = {f"TANK-CR{i + 1:02d}": empty_accumulator(f"TANK-CR{i + 1:02d}", 1) for i in range(max(1, tanks))}
        processed = 0
        for b_idx in range(max(1, batches)):
            b_start = time.perf_counter()
            raw = generate_synthetic_jigs(per_batch, tanks, wm, seed=seed + b_idx)
            part = ingest_jig_samples(raw, policy)
            for chunk in iter_bounded_chunks(part.all_in_window, chunk_size=64):
                for tank_id in list(tanks_acc):
                    t_samples = [s for s in chunk if s.tank_id == tank_id]
                    if not t_samples:
                        continue
                    shard_acc = reduce_shard(tank_id, t_samples, 1)
                    tanks_acc[tank_id] = merge_accumulators(tanks_acc[tank_id], shard_acc)
                    commit_gradient_step(accumulate_micro_batch(empty_grad_accumulator(tank_id, 1), t_samples, grad_cfg), grad_cfg, b_idx)
                    nb = normalize_tank_samples(tank_id, t_samples, norm_rule, precomputed_stats=to_baseline_stats(shard_acc))
                    evaluate_tank_burn_risk(nb, summarize_accumulator(shard_acc), burn_policy)
            processed += len(raw)
            batch_latencies_ms.append((time.perf_counter() - b_start) * 1000.0)
        elapsed_ms = max(1e-3, (time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    sorted_lat = sorted(batch_latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat))) - 1)
    return BenchReport(
        processed, max(1, batches), max(1, tanks), elapsed_ms,
        processed / (elapsed_ms / 1000.0), sorted_lat[max(0, p95_idx)] if sorted_lat else 0.0,
        peak_bytes / 1024.0, peak_bytes / float(max(1, processed)),
    )


class AmpereReplayBench:
    """Facade wrapping parity verification, fault replay, and O(N) benchmarking."""

    def __init__(self, seed: int = 9913) -> None:
        self._seed = seed

    def verify_parity(self, samples: Sequence[JigCurrentSample], watermark_ms: int) -> ParityCheckReport:
        return verify_five_mode_parity(samples, watermark_ms=watermark_ms, seed=self._seed)

    def replay_faults(self) -> FaultReplayReport:
        return run_fault_replay(seed=self._seed)

    def benchmark(self, items: int = 400, batches: int = 4, tanks: int = 2) -> BenchReport:
        return run_memory_latency_bench(items=items, batches=batches, tanks=tanks, seed=self._seed)

    def shadow_benchmark(self, items: int = 400, batches: int = 4, tanks: int = 2) -> ShadowBenchReport:
        return run_shadow_canary_bench(items=items, batches=batches, tanks=tanks, seed=self._seed)


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(math.ceil(0.95 * len(ordered))) - 1)
    return ordered[max(0, idx)]


def run_shadow_canary_bench(
    items: int = 400, batches: int = 4, tanks: int = 2, seed: int = 9913
) -> ShadowBenchReport:
    """Compare shadow replay latency/memory against the production path in one process.

    Guarantees exercised: shadow replay must not regress production batch latency
    (the production path is measured independently and never blocked), only
    tank-level summary checkpoints are retained (linear O(N) memory), and the
    production state_version remains frozen throughout the shadow trial.
    """
    from chrome_rect_align.workflow import PlatingAlignmentWorkflow  # local import keeps DAG acyclic

    wm = 1_700_000_100_000
    per_batch = max(1, items // max(1, batches))
    wf = PlatingAlignmentWorkflow(":memory:")
    prod_latencies: list[float] = []
    shadow_latencies: list[float] = []
    tracemalloc.start()
    try:
        wf.register_rule(
            rule_version=42, target_cd_ma=100_000_005.0, max_cd_delta=45.0,
            activate=False, shadow=True,
        )
        wf.start_shadow_trial(
            trial_id="bench-shadow", candidate_version=42,
            pacing=ShadowPacingPolicy(min_steps=batches, max_steps=batches * 4,
                                      max_watermark_span_ms=10**12),
        )
        processed = 0
        for b_idx in range(max(1, batches)):
            raw = generate_synthetic_jigs(per_batch, tanks, wm, seed=seed + b_idx, include_faults=False)
            t_prod = time.perf_counter()
            wf.align_batch(raw, watermark_ms=wm + b_idx, commit_key=f"bench-prod-{b_idx}")
            prod_latencies.append((time.perf_counter() - t_prod) * 1000.0)

            # Freeze the production checkpoint immediately before shadow replay.
            prod_state_before = {
                c.tank_id: c.state_version for c in wf.store.list_checkpoints(1)
            }
            t_sh = time.perf_counter()
            wf.replay_shadow_batch(
                trial_id="bench-shadow", samples=raw, watermark_ms=wm + b_idx,
                commit_key=f"bench-shadow-{b_idx}",
            )
            shadow_latencies.append((time.perf_counter() - t_sh) * 1000.0)
            prod_state_after = {
                c.tank_id: c.state_version for c in wf.store.list_checkpoints(1)
            }
            if prod_state_before != prod_state_after:
                raise RuntimeError("shadow replay mutated production tank checkpoints")
            processed += len(raw)

        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        wf.close()

    prod_p95, shadow_p95 = _p95(prod_latencies), _p95(shadow_latencies)
    return ShadowBenchReport(
        items=processed, batches=max(1, batches), tanks=max(1, tanks),
        production_p95_latency_ms=prod_p95, shadow_p95_latency_ms=shadow_p95,
        latency_ratio_shadow_over_prod=(shadow_p95 / prod_p95) if prod_p95 > 0 else 0.0,
        peak_memory_kb=peak_bytes / 1024.0,
        shadow_bytes_per_item=peak_bytes / float(max(1, processed)),
        production_state_version_unchanged=True,
    )
