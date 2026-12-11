"""Unit tests for shadow canary trials, pacing arbitration, and recipe publish idempotency."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from chrome_rect_align.anode_jig_loader import JigCurrentSample
from chrome_rect_align.http_api import PlatingHttpRouter
from chrome_rect_align.rectifier_ckpt_db import (
    CommitConflictError,
    RuleVersionConflictError,
    RuleVersionNotFoundError,
    ShadowTrialConflictError,
)
from chrome_rect_align.shadow_canary import (
    ShadowCanaryEngine,
    ShadowPacingPolicy,
    ShadowTrialSnapshot,
    VERDICT_ABORT,
    VERDICT_HOLD,
    VERDICT_PROMOTE,
    VERDICT_TRIAL_CLOSED,
    arbitrate_trial,
)
from chrome_rect_align.workflow import PlatingAlignmentWorkflow

WM = 1_700_000_100_000


def _clean_batch(seed: int, wm: int = WM, tanks: int = 2, size: int = 12, drift: float = 0.0):
    rng = random.Random(seed)
    return [
        JigCurrentSample(
            f"TANK-CR{(i % tanks) + 1:02d}", "SHARD-A", f"J{i:03d}", i, wm - 20 + i,
            100_000_000.0 + drift + rng.uniform(-2.0, 2.0),
            55.0 + rng.uniform(-0.4, 0.4),
        )
        for i in range(size)
    ]


def _burn_batch(seed: int, wm: int = WM) -> list[JigCurrentSample]:
    rng = random.Random(seed)
    samples = _clean_batch(seed, wm=wm)
    # Inject a severe edge-burn spike on the first jig.
    first = samples[0]
    object.__setattr__(first, "current_density_ma", 100_000_000.0 + 900.0)
    return samples


class TestRecipePublishIdempotency(unittest.TestCase):
    """Duplicate recipe publication must be stable; content drift must be rejected."""

    def test_identical_republish_is_idempotent_and_drift_conflicts(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            first = wf.register_rule(
                rule_version=5, target_cd_ma=100_000_040.0, activate=False, shadow=True, note="candidate",
            )
            second = wf.register_rule(
                rule_version=5, target_cd_ma=100_000_040.0, activate=False, shadow=True, note="candidate",
            )
            self.assertEqual(first.content_digest, second.content_digest)
            self.assertEqual(second.status, "SHADOW")
            # Production ACTIVE version is untouched by SHADOW publication.
            self.assertEqual(wf.active_rule.rule_version, 1)
            with self.assertRaises(RuleVersionConflictError):
                wf.register_rule(
                    rule_version=5, target_cd_ma=100_000_999.0, activate=False, shadow=True,
                )
            # The conflicting publish must not have mutated the stored recipe.
            stored = wf.store.get_rule(5)
            assert stored is not None
            self.assertEqual(stored.target_cd_ma, 100_000_040.0)
        finally:
            wf.close()

    def test_only_one_active_rule_after_republish(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            wf.register_rule(rule_version=6, target_cd_ma=100_000_010.0, activate=True)
            wf.register_rule(rule_version=6, target_cd_ma=100_000_010.0, activate=True)
            active = [r for r in wf.store.list_rule_versions() if r.status == "ACTIVE"]
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0].rule_version, 6)
        finally:
            wf.close()


class TestShadowCanaryLifecycle(unittest.TestCase):
    """Shadow trial isolation, idempotent replay, arbitration, and promotion."""

    def _start(self, wf: PlatingAlignmentWorkflow, trial_id: str = "T", version: int = 7,
               min_steps: int = 2, max_steps: int = 5) -> None:
        wf.register_rule(rule_version=version, target_cd_ma=100_000_000.0, activate=False, shadow=True)
        wf.start_shadow_trial(
            trial_id=trial_id, candidate_version=version,
            pacing=ShadowPacingPolicy(min_steps=min_steps, max_steps=max_steps,
                                      max_watermark_span_ms=10**12),
        )

    def test_shadow_replay_never_mutates_production_state(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            prod = wf.align_batch(_clean_batch(1), watermark_ms=WM, commit_key="prod-1")
            before = {t: r["state_version"] for t, r in prod.tank_results.items()}
            self._start(wf)
            for i in range(3):
                wf.replay_shadow_batch(
                    trial_id="T", samples=_clean_batch(10 + i, wm=WM + i * 1000),
                    watermark_ms=WM + i * 1000, commit_key=f"sh-{i}",
                )
            state = wf.get_state_snapshot()
            after = {c["tank_id"]: c["state_version"] for c in state["checkpoints"]}
            self.assertEqual(before, after)
            self.assertEqual(state["active_rule"]["rule_version"], 1)
            # No production checkpoints exist for the shadow candidate version.
            self.assertEqual(len(wf.store.list_checkpoints(7)), 0)
            shadow_ckpts = wf.store.list_shadow_checkpoints("T")
            self.assertTrue(shadow_ckpts)
        finally:
            wf.close()

    def test_duplicate_shadow_batch_is_stable_idempotent_replay(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            self._start(wf)
            batch = _clean_batch(2)
            first = wf.replay_shadow_batch(trial_id="T", samples=batch, watermark_ms=WM, commit_key="k-1")
            dup = wf.replay_shadow_batch(trial_id="T", samples=batch, watermark_ms=WM, commit_key="k-1")
            self.assertFalse(first.idempotent_replay)
            self.assertTrue(dup.idempotent_replay)
            self.assertEqual(first.seq, dup.seq)
            digest_a = wf.shadow_evidence_digest("T")
            again = wf.replay_shadow_batch(trial_id="T", samples=batch, watermark_ms=WM, commit_key="k-1")
            self.assertTrue(again.idempotent_replay)
            self.assertEqual(digest_a, wf.shadow_evidence_digest("T"))
        finally:
            wf.close()

    def test_same_commit_key_with_different_payload_is_conflict(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            self._start(wf)
            wf.replay_shadow_batch(trial_id="T", samples=_clean_batch(1), watermark_ms=WM, commit_key="k")
            with self.assertRaises(CommitConflictError):
                wf.replay_shadow_batch(
                    trial_id="T", samples=_clean_batch(2), watermark_ms=WM, commit_key="k",
                )
        finally:
            wf.close()

    def test_out_of_order_replay_converges_to_identical_checkpoints(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        ref = PlatingAlignmentWorkflow(":memory:")
        try:
            self._start(wf, trial_id="T")
            ref.register_rule(rule_version=7, target_cd_ma=100_000_000.0, activate=False, shadow=True)
            ref.start_shadow_trial(
                trial_id="R", candidate_version=7,
                pacing=ShadowPacingPolicy(min_steps=2, max_steps=5, max_watermark_span_ms=10**12),
            )
            batches = [_clean_batch(100 + i, wm=WM + i * 1000) for i in range(3)]
            for i, batch in enumerate(batches):
                ref.replay_shadow_batch(
                    trial_id="R", samples=batch, watermark_ms=WM + i * 1000, commit_key=f"r-{i}",
                )
            shuffled_order = list(batches)
            random.Random(31).shuffle(shuffled_order)
            for i, batch in enumerate(shuffled_order):
                original_index = batches.index(batch)
                wf.replay_shadow_batch(
                    trial_id="T", samples=batch,
                    watermark_ms=WM + original_index * 1000, commit_key=f"t-{original_index}",
                )
            sig_t = sorted((c.tank_id, c.mean_cd, c.std_cd, c.state_version,
                            c.accumulator.to_dict()["sum_dx_cd"])
                           for c in wf.store.list_shadow_checkpoints("T"))
            sig_r = sorted((c.tank_id, c.mean_cd, c.std_cd, c.state_version,
                            c.accumulator.to_dict()["sum_dx_cd"])
                           for c in ref.store.list_shadow_checkpoints("R"))
            self.assertEqual(sig_t, sig_r)
        finally:
            wf.close()
            ref.close()

    def test_restart_from_file_db_preserves_ledger_and_reconciles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "shadow.db"
            wf = PlatingAlignmentWorkflow(db_path)
            self._start(wf)
            batch = _clean_batch(4)
            wf.replay_shadow_batch(trial_id="T", samples=batch, watermark_ms=WM, commit_key="k-1")
            digest_before = wf.shadow_evidence_digest("T")
            verdict_before = wf.get_shadow_verdict("T").to_dict()
            wf.close()

            reopened = PlatingAlignmentWorkflow(db_path)
            try:
                self.assertEqual(reopened.shadow_evidence_digest("T"), digest_before)
                self.assertEqual(reopened.get_shadow_verdict("T").to_dict(), verdict_before)
                # Replaying the same batch after restart remains an idempotent no-op.
                replay = reopened.replay_shadow_batch(
                    trial_id="T", samples=batch, watermark_ms=WM, commit_key="k-1",
                )
                self.assertTrue(replay.idempotent_replay)
                self.assertEqual(reopened.shadow_evidence_digest("T"), digest_before)
            finally:
                reopened.close()

    def test_pacing_hold_promote_abort_verdicts(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            self._start(wf, min_steps=3, max_steps=4)
            wf.replay_shadow_batch(trial_id="T", samples=_clean_batch(1), watermark_ms=WM, commit_key="b1")
            self.assertEqual(wf.get_shadow_verdict("T").verdict, VERDICT_HOLD)
            wf.replay_shadow_batch(trial_id="T", samples=_clean_batch(2, wm=WM + 1000),
                                   watermark_ms=WM + 1000, commit_key="b2")
            self.assertEqual(wf.get_shadow_verdict("T").verdict, VERDICT_HOLD)
            wf.replay_shadow_batch(trial_id="T", samples=_clean_batch(3, wm=WM + 2000),
                                   watermark_ms=WM + 2000, commit_key="b3")
            self.assertEqual(wf.get_shadow_verdict("T").verdict, VERDICT_PROMOTE)
        finally:
            wf.close()

    def test_burn_spike_forces_abort_and_blocks_promotion(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            self._start(wf, min_steps=1, max_steps=4)
            wf.replay_shadow_batch(trial_id="T", samples=_burn_batch(7), watermark_ms=WM, commit_key="b")
            verdict = wf.get_shadow_verdict("T")
            self.assertEqual(verdict.verdict, VERDICT_ABORT)
            with self.assertRaises(ShadowTrialConflictError):
                wf.promote_shadow_trial("T")
            abort = wf.abort_shadow_trial("T", reason="burn risk")
            self.assertEqual(abort.trial.status, "ABORTED")
            self.assertEqual(wf.get_shadow_verdict("T").verdict, VERDICT_TRIAL_CLOSED)
        finally:
            wf.close()

    def test_window_exhaustion_without_min_steps_aborts(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            wf.register_rule(rule_version=8, target_cd_ma=100_000_000.0, activate=False, shadow=True)
            # Trial needs 3 steps but the watermark window closes after 500 ms,
            # so two observed batches exhaust the pacing window prematurely.
            wf.start_shadow_trial(
                trial_id="W", candidate_version=8,
                pacing=ShadowPacingPolicy(min_steps=3, max_steps=6, max_watermark_span_ms=500),
            )
            wf.replay_shadow_batch(trial_id="W", samples=_clean_batch(1, wm=WM),
                                   watermark_ms=WM, commit_key="b1")
            wf.replay_shadow_batch(trial_id="W", samples=_clean_batch(2, wm=WM + 1000),
                                   watermark_ms=WM + 1000, commit_key="b2")
            verdict = wf.get_shadow_verdict("W")
            self.assertEqual(verdict.verdict, VERDICT_ABORT)
            self.assertEqual(verdict.reason, "max_steps_or_span_exhausted")
        finally:
            wf.close()

    def test_promotion_activates_candidate_and_resets_gradient_rhythm(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            self._start(wf, version=11, min_steps=1, max_steps=3)
            wf.replay_shadow_batch(trial_id="T", samples=_clean_batch(1), watermark_ms=WM, commit_key="b")
            # Advance the production scheduler several steps so its clock is non-zero.
            for i in range(3):
                wf.align_batch(_clean_batch(50 + i, wm=WM - 5000 + i * 100),
                               watermark_ms=WM - 5000 + i * 100, commit_key=f"prod-{i}")
            result = wf.promote_shadow_trial("T")
            self.assertEqual(result["active_version"], 11)
            self.assertEqual(wf.active_rule.rule_version, 11)
            post = wf.align_batch(_clean_batch(9, wm=WM + 5000),
                                  watermark_ms=WM + 5000, commit_key="prod-after")
            for tank in post.tank_results.values():
                self.assertEqual(tank["gradient"]["step_index"], 0)
            # Resolved trials reject further replay.
            with self.assertRaises(ShadowTrialConflictError):
                wf.replay_shadow_batch(trial_id="T", samples=_clean_batch(2),
                                       watermark_ms=WM + 6000, commit_key="late")
        finally:
            wf.close()

    def test_rollback_also_restarts_gradient_step_clock(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            wf.align_batch(_clean_batch(1), watermark_ms=WM, commit_key="p1")
            wf.align_batch(_clean_batch(2, wm=WM + 100), watermark_ms=WM + 100, commit_key="p2")
            wf.register_rule(rule_version=12, target_cd_ma=100_000_012.0, activate=True)
            wf.align_batch(_clean_batch(3, wm=WM + 200), watermark_ms=WM + 200, commit_key="p3")
            wf.rollback_rule(1)
            rolled = wf.align_batch(_clean_batch(4, wm=WM + 300),
                                    watermark_ms=WM + 300, commit_key="p4")
            for tank in rolled.tank_results.values():
                self.assertEqual(tank["gradient"]["step_index"], 0)
        finally:
            wf.close()

    def test_unknown_candidate_and_duplicate_open_trial_rejected(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            with self.assertRaises(RuleVersionNotFoundError):
                wf.start_shadow_trial(trial_id="X", candidate_version=99)
            self._start(wf, trial_id="T", version=13)
            with self.assertRaises(ShadowTrialConflictError):
                wf.start_shadow_trial(trial_id="T2", candidate_version=13)
        finally:
            wf.close()

    def test_arbiter_handles_closed_trial_and_evidence_digest(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            self._start(wf, version=14, min_steps=1, max_steps=2)
            wf.replay_shadow_batch(trial_id="T", samples=_clean_batch(1), watermark_ms=WM, commit_key="b")
            snapshot: ShadowTrialSnapshot = wf.get_shadow_snapshot("T")
            rule = wf.store.get_rule(14)
            assert rule is not None
            verdict = arbitrate_trial(snapshot, rule.target_cd_ma,
                                      ShadowPacingPolicy(min_steps=1, max_steps=2,
                                                         max_watermark_span_ms=10**12))
            self.assertEqual(verdict.verdict, VERDICT_PROMOTE)
            digest = wf.shadow_evidence_digest("T")
            self.assertEqual(len(digest), 24)
            engine = ShadowCanaryEngine(wf.store)
            self.assertEqual(engine.evidence_digest(snapshot), digest)
        finally:
            wf.close()


class TestShadowHttpEndpoints(unittest.TestCase):
    """HTTP surface for shadow trials, including conflict and not-found status codes."""

    def test_shadow_http_lifecycle(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            router = PlatingHttpRouter(wf)
            reg_status, _ = router.dispatch(
                "POST", "/api/v1/plating/rollback",
                {"register": {"rule_version": 21, "target_cd_ma": 100_000_000.0, "shadow": True,
                              "activate": False}},
            )
            self.assertEqual(reg_status, 200)
            s_start, p_start = router.dispatch(
                "POST", "/api/v1/plating/shadow/trials",
                {"trial_id": "http-trial", "candidate_version": 21,
                 "pacing": {"min_steps": 1, "max_steps": 3, "max_watermark_span_ms": 10**12}},
            )
            self.assertEqual(s_start, 200)
            self.assertEqual(p_start["trial"]["status"], "OPEN")

            s_replay, p_replay = router.dispatch(
                "POST", "/api/v1/plating/shadow/replay",
                {"trial_id": "http-trial", "watermark_ms": WM,
                 "samples": [s.to_dict() for s in _clean_batch(1)]},
            )
            self.assertEqual(s_replay, 200)
            self.assertIn("verdict", p_replay)

            s_verdict, p_verdict = router.dispatch(
                "GET", "/api/v1/plating/shadow/verdict?trial_id=http-trial"
            )
            self.assertEqual(s_verdict, 200)
            self.assertEqual(p_verdict["verdict"], VERDICT_PROMOTE)

            s_evidence, p_evidence = router.dispatch(
                "GET", "/api/v1/plating/shadow/evidence?trial_id=http-trial"
            )
            self.assertEqual(s_evidence, 200)
            self.assertIn("evidence_digest", p_evidence)

            s_promote, p_promote = router.dispatch(
                "POST", "/api/v1/plating/shadow/promote", {"trial_id": "http-trial"}
            )
            self.assertEqual(s_promote, 200)
            self.assertEqual(p_promote["active_version"], 21)

            s_missing, p_missing = router.dispatch(
                "GET", "/api/v1/plating/shadow/verdict?trial_id=missing"
            )
            self.assertEqual(s_missing, 404)
            self.assertEqual(p_missing["error"], "trial_not_found")
        finally:
            wf.close()

    def test_shadow_http_conflict_statuses(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            router = PlatingHttpRouter(wf)
            router.dispatch(
                "POST", "/api/v1/plating/rollback",
                {"register": {"rule_version": 22, "target_cd_ma": 100_000_000.0, "shadow": True,
                              "activate": False}},
            )
            s_drift, p_drift = router.dispatch(
                "POST", "/api/v1/plating/rollback",
                {"register": {"rule_version": 22, "target_cd_ma": 999.0, "shadow": True,
                              "activate": False}},
            )
            self.assertEqual(s_drift, 409)
            self.assertEqual(p_drift["error"], "rule_version_conflict")

            router.dispatch(
                "POST", "/api/v1/plating/shadow/trials",
                {"trial_id": "C", "candidate_version": 22},
            )
            s_dup, _ = router.dispatch(
                "POST", "/api/v1/plating/shadow/trials",
                {"trial_id": "C", "candidate_version": 22},
            )
            self.assertEqual(s_dup, 409)
        finally:
            wf.close()


if __name__ == "__main__":
    unittest.main()
