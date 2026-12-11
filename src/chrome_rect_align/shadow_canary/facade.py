"""Shadow canary engine: isolated pre-production recipe trials and pacing arbitration.

The shadow pipeline replays production jig batches against a candidate SHADOW
recipe using its own loader / normalizer / reducer / gradient scheduler / burn
arbiter instances. It never mutates the ACTIVE rule, production tank
checkpoints, or the production gradient clock, so in-production rectifier
current is unaffected while a new trivalent-chromium recipe is being assessed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from chrome_rect_align.anode_jig_loader import (
    AnodeJigLoader,
    JigCurrentSample,
    LoaderPolicy,
    partition_by_tank_and_shard,
)
from chrome_rect_align.bath_ampere_norm import BathAmpereNormalizer, BathNormRule, normalize_tank_samples
from chrome_rect_align.burn_edge_arbiter import BurnArbiterPolicy, BurnEdgeArbiter
from chrome_rect_align.plating_grad_sched import GradSchedConfig, PlatingGradScheduler
from chrome_rect_align.rectifier_ckpt_db import (
    BathRuleVersion,
    RectifierCheckpointStore,
    RuleVersionNotFoundError,
    ShadowTrialConflictError,
)
from chrome_rect_align.tank_cell_reducer import (
    empty_accumulator,
    merge_accumulators,
    reduce_shard,
    summarize_accumulator,
    to_baseline_stats,
)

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


def build_tank_metric(
    checkpoint,  # type: ignore[no-untyped-def]
    candidate_target_ma: float,
) -> ShadowTankMetric:
    """Derive a quality metric from a persisted shadow tank checkpoint."""
    active = max(1, checkpoint.active_count)
    summary = summarize_accumulator(checkpoint.accumulator)
    burn_rate = checkpoint.burn_quarantined / float(active)
    pinhole_rate = checkpoint.pinhole_count / float(active)
    mean_offset = abs(summary.mean_cd - float(candidate_target_ma))
    return ShadowTankMetric(
        tank_id=checkpoint.tank_id,
        active_count=checkpoint.active_count,
        burn_quarantined=checkpoint.burn_quarantined,
        pinhole_count=checkpoint.pinhole_count,
        burn_rate=burn_rate,
        pinhole_rate=pinhole_rate,
        mean_target_offset_ma=mean_offset,
        mean_cd=summary.mean_cd,
    )


def arbitrate_trial(
    snapshot: ShadowTrialSnapshot,
    candidate_target_ma: float,
    policy: ShadowPacingPolicy,
) -> ShadowPacingVerdict:
    """Rule on promotion pace: HOLD while gathering evidence, PROMOTE on gates, ABORT on breach.

    The arbiter protects both failure modes called out by the plating line:
    switching too early (underplating / edge burn) is blocked until the
    minimum observation window passes, while dragging the trial out past the
    maximum steps or watermark span (delaying the bath changeover) forces an
    explicit ABORT verdict with retained evidence.
    """
    trial = snapshot.trial
    metrics = tuple(
        build_tank_metric(ckpt, candidate_target_ma) for ckpt in snapshot.checkpoints
    )
    steps = len(snapshot.batches)
    if snapshot.batches:
        wm_lo = min(b.watermark_ms for b in snapshot.batches)
        wm_hi = max(b.watermark_ms for b in snapshot.batches)
        span = wm_hi - wm_lo
    else:
        span = 0

    gates = {
        "min_steps": policy.min_steps,
        "max_steps": policy.max_steps,
        "max_watermark_span_ms": policy.max_watermark_span_ms,
        "max_burn_quarantine_rate": policy.max_burn_quarantine_rate,
        "max_pinhole_rate": policy.max_pinhole_rate,
        "max_target_offset_ma": policy.max_target_offset_ma,
    }

    if trial.status != "OPEN":
        return ShadowPacingVerdict(
            trial.trial_id, VERDICT_TRIAL_CLOSED, REASON_TRIAL_CLOSED, steps, span,
            policy.min_steps, policy.max_steps, metrics, gates,
        )

    burn_breach = any(m.burn_rate > policy.max_burn_quarantine_rate for m in metrics)
    pinhole_breach = any(m.pinhole_rate > policy.max_pinhole_rate for m in metrics)
    drift_breach = any(m.mean_target_offset_ma > policy.max_target_offset_ma for m in metrics)
    window_exhausted = steps >= policy.max_steps or span >= policy.max_watermark_span_ms
    window_satisfied = steps >= policy.min_steps

    # Quality-gate breaches always veto promotion regardless of the window.
    if burn_breach:
        verdict, reason = VERDICT_ABORT, REASON_BURN_RATE
    elif pinhole_breach:
        verdict, reason = VERDICT_ABORT, REASON_PINHOLE_RATE
    elif drift_breach:
        verdict, reason = VERDICT_ABORT, REASON_TARGET_DRIFT
    elif window_exhausted and not window_satisfied:
        # Trial ran out of pacing budget before enough evidence was gathered:
        # switching now would risk underplating / edge burn, so force an abort.
        verdict, reason = VERDICT_ABORT, REASON_WINDOW_EXHAUSTED
    elif window_satisfied:
        # Enough evidence has been collected; promote as soon as gates hold,
        # which also prevents the trial from stalling the bath changeover.
        verdict, reason = VERDICT_PROMOTE, REASON_GATES_PASSED
    else:
        verdict, reason = VERDICT_HOLD, REASON_GATES_PASSED

    return ShadowPacingVerdict(
        trial.trial_id, verdict, reason, steps, span,
        policy.min_steps, policy.max_steps, metrics, gates,
    )


class ShadowCanaryEngine:
    """Runs candidate-recipe shadow trials with fully isolated pipeline state."""

    def __init__(self, store: RectifierCheckpointStore) -> None:
        self._store = store
        self._loader = AnodeJigLoader(LoaderPolicy(watermark_ms=0))
        self._schedulers: dict[str, PlatingGradScheduler] = {}

    @property
    def store(self) -> RectifierCheckpointStore:
        return self._store

    def close(self) -> None:
        self._schedulers.clear()

    def _require_candidate(self, candidate_version: int) -> BathRuleVersion:
        rule = self._store.get_rule(candidate_version)
        if rule is None:
            raise RuleVersionNotFoundError(f"Unknown candidate rule_version: {candidate_version}")
        return rule

    def start_trial(
        self, *, trial_id: str, candidate_version: int, policy: ShadowPacingPolicy | None = None,
        baseline_version: int | None = None,
    ) -> ShadowTrialSnapshot:
        """Register a SHADOW recipe trial without touching the ACTIVE recipe."""
        candidate = self._require_candidate(candidate_version)
        if candidate.status != "SHADOW":
            raise ShadowTrialConflictError(
                f"candidate rule_version={candidate_version} must be SHADOW, got {candidate.status}"
            )
        base_ver = baseline_version if baseline_version is not None else self._store.get_active_rule().rule_version
        pacing = policy or ShadowPacingPolicy()
        self._store.create_shadow_trial(
            trial_id=trial_id, candidate_version=candidate_version, baseline_version=base_ver,
            min_steps=pacing.min_steps, max_steps=pacing.max_steps,
            max_watermark_span_ms=pacing.max_watermark_span_ms,
        )
        self._schedulers[trial_id] = PlatingGradScheduler(self._grad_config(candidate))
        return self.get_trial_snapshot(trial_id)

    @staticmethod
    def _grad_config(rule: BathRuleVersion) -> GradSchedConfig:
        return GradSchedConfig(
            rule.rule_version, rule.target_cd_ma, rule.max_cd_delta,
            rule.max_grad_norm, rule.learning_rate,
        )

    def _scheduler_for(self, trial_id: str, rule: BathRuleVersion) -> PlatingGradScheduler:
        scheduler = self._schedulers.get(trial_id)
        if scheduler is None or scheduler.config.rule_version != rule.rule_version:
            scheduler = PlatingGradScheduler(self._grad_config(rule))
            self._schedulers[trial_id] = scheduler
        return scheduler

    def replay_batch(
        self, *, trial_id: str, samples: Sequence[JigCurrentSample], watermark_ms: int,
        commit_key: str | None = None,
    ) -> ShadowBatchOutcome:
        """Replay one production batch into the shadow pipeline and persist evidence."""
        trial = self._store.get_shadow_trial(trial_id)
        if trial is None:
            raise ShadowTrialConflictError(f"unknown shadow trial: {trial_id}")
        if trial.status != "OPEN":
            raise ShadowTrialConflictError(
                f"shadow trial {trial_id} is {trial.status} and no longer accepts batches"
            )
        rule = self._require_candidate(trial.candidate_version)
        self._loader.update_watermark(watermark_ms)
        partition = self._loader.load(samples)
        grouped = partition_by_tank_and_shard(partition)
        effective_key = commit_key or (
            f"shadow:{trial_id}:v{rule.rule_version}:{watermark_ms}:{partition.payload_digest[:12]}"
        )

        normalizer = BathAmpereNormalizer(
            BathNormRule(rule.rule_version, rule.target_cd_ma, rule.max_cd_delta)
        )
        arbiter = BurnEdgeArbiter(BurnArbiterPolicy(rule.rule_version, rule.burn_threshold))
        scheduler = self._scheduler_for(trial_id, rule)

        tank_deltas: list[ShadowTankDelta] = []
        for tank_id in sorted(grouped):
            shards = grouped[tank_id]
            delta_acc = empty_accumulator(tank_id, rule.rule_version)
            tank_samples = []
            for shard_id in sorted(shards):
                shard_samples = shards[shard_id]
                tank_samples.extend(shard_samples)
                delta_acc = merge_accumulators(
                    delta_acc, reduce_shard(tank_id, shard_samples, rule.rule_version)
                )
                scheduler.accumulate(tank_id, shard_samples)
            grad_update = scheduler.commit(tank_id)
            delta_summary = summarize_accumulator(delta_acc)
            norm_batch = normalize_tank_samples(
                tank_id, tank_samples, normalizer.rule,
                precomputed_stats=to_baseline_stats(delta_acc),
            )
            burn_report = arbiter.evaluate(norm_batch, delta_summary)
            tank_deltas.append(ShadowTankDelta(tank_id, delta_acc, grad_update, burn_report))

        tank_payload = {
            d.tank_id: {
                "delta_accum": d.delta_accum,
                "grad_update": d.grad_update,
                "burn_report": d.burn_report,
            }
            for d in tank_deltas
        }
        outcome = self._store.commit_shadow_batch(
            trial_id=trial_id, commit_key=effective_key, watermark_ms=watermark_ms,
            payload_digest=partition.payload_digest, batch_count=len(samples),
            active_count=len(partition.active_samples), tank_deltas=tank_payload,
        )
        return ShadowBatchOutcome(
            trial_id, outcome.seq, effective_key, watermark_ms, outcome.idempotent_replay,
            len(samples), len(partition.active_samples), tuple(tank_deltas),
        )

    def get_trial_snapshot(self, trial_id: str) -> ShadowTrialSnapshot:
        trial = self._store.get_shadow_trial(trial_id)
        if trial is None:
            raise ShadowTrialConflictError(f"unknown shadow trial: {trial_id}")
        return ShadowTrialSnapshot(
            trial=trial,
            batches=self._store.list_shadow_batches(trial_id),
            checkpoints=self._store.list_shadow_checkpoints(trial_id),
        )

    def get_pacing_verdict(
        self, trial_id: str, policy: ShadowPacingPolicy | None = None
    ) -> ShadowPacingVerdict:
        snapshot = self.get_trial_snapshot(trial_id)
        rule = self._require_candidate(snapshot.trial.candidate_version)
        pacing = policy or ShadowPacingPolicy(
            min_steps=snapshot.trial.min_steps,
            max_steps=snapshot.trial.max_steps,
            max_watermark_span_ms=snapshot.trial.max_watermark_span_ms,
        )
        return arbitrate_trial(snapshot, rule.target_cd_ma, pacing)

    def promote(self, trial_id: str, *, force: bool = False) -> dict[str, object]:
        """Promote a validated candidate; promotion is refused unless the arbiter allows it."""
        verdict = self.get_pacing_verdict(trial_id)
        if not force and verdict.verdict != VERDICT_PROMOTE:
            raise ShadowTrialConflictError(
                f"cannot promote trial {trial_id}: verdict={verdict.verdict}, reason={verdict.reason}"
            )
        reason = f"{verdict.reason};steps={verdict.observed_steps};span_ms={verdict.watermark_span_ms}"
        outcome = self._store.promote_shadow_candidate(trial_id=trial_id, reason=reason)
        self._schedulers.pop(trial_id, None)
        return {
            "previous_version": outcome.previous_version,
            "active_version": outcome.active_version,
            "active_rule": outcome.active_rule.to_dict(),
            "isolated_checkpoints": outcome.isolated_checkpoint_count,
            "verdict": verdict.to_dict(),
        }

    def abort(self, trial_id: str, *, reason: str = "manual_abort") -> ShadowTrialSnapshot:
        self._store.resolve_shadow_trial(
            trial_id=trial_id, status="ABORTED", decision=VERDICT_ABORT, reason=reason
        )
        self._schedulers.pop(trial_id, None)
        return self.get_trial_snapshot(trial_id)

    @staticmethod
    def evidence_digest(snapshot: ShadowTrialSnapshot) -> str:
        """Deterministic SHA-256 fingerprint of trial ledger and checkpoints."""
        hasher = hashlib.sha256()
        hasher.update(
            f"{snapshot.trial.trial_id}|{snapshot.trial.candidate_version}|{snapshot.trial.status}\n".encode()
        )
        for batch in snapshot.batches:
            hasher.update(
                f"{batch.seq}|{batch.commit_key}|{batch.watermark_ms}|{batch.payload_digest}\n".encode()
            )
        for ckpt in snapshot.checkpoints:
            hasher.update(
                f"{ckpt.tank_id}|{ckpt.state_version}|{ckpt.mean_cd}|{ckpt.std_cd}|"
                f"{ckpt.grad_norm}|{ckpt.burn_quarantined}|{ckpt.pinhole_count}\n".encode()
            )
        return hasher.hexdigest()[:24]
