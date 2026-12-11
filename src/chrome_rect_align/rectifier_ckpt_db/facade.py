"""SQLite WAL checkpoint store with BEGIN IMMEDIATE optimistic locking and rollback."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from chrome_rect_align.burn_edge_arbiter.schemas import TankBurnReport
from chrome_rect_align.plating_grad_sched.schemas import RectifierStepUpdate
from chrome_rect_align.tank_cell_reducer.facade import (
    empty_accumulator,
    merge_accumulators,
    retract_accumulator,
    summarize_accumulator,
)
from chrome_rect_align.tank_cell_reducer.schemas import TankCellAccumulator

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

_SCHEMA_STMTS = (
    """CREATE TABLE IF NOT EXISTS bath_rule_versions (
        rule_version INTEGER PRIMARY KEY, target_cd_ma REAL NOT NULL, max_cd_delta REAL NOT NULL,
        burn_threshold REAL NOT NULL, max_grad_norm REAL NOT NULL, learning_rate REAL NOT NULL,
        status TEXT NOT NULL, created_at_ms INTEGER NOT NULL, note TEXT NOT NULL,
        content_digest TEXT NOT NULL DEFAULT '')""",
    """CREATE TABLE IF NOT EXISTS jig_commits (
        commit_key TEXT PRIMARY KEY, tank_id TEXT NOT NULL, rule_version INTEGER NOT NULL,
        watermark_ms INTEGER NOT NULL, sample_count INTEGER NOT NULL, active_count INTEGER NOT NULL,
        payload_digest TEXT NOT NULL, status TEXT NOT NULL, retracted INTEGER NOT NULL DEFAULT 0,
        delta_accum_json TEXT NOT NULL, committed_at_ms INTEGER NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS tank_checkpoints (
        tank_id TEXT NOT NULL, rule_version INTEGER NOT NULL, state_version INTEGER NOT NULL,
        watermark_ms INTEGER NOT NULL, active_count INTEGER NOT NULL, masked_count INTEGER NOT NULL,
        mean_cd TEXT NOT NULL, std_cd TEXT NOT NULL, grad_norm TEXT NOT NULL,
        burn_quarantined INTEGER NOT NULL, accum_json TEXT NOT NULL, updated_at_ms INTEGER NOT NULL,
        PRIMARY KEY (tank_id, rule_version))""",
    """CREATE TABLE IF NOT EXISTS shadow_trials (
        trial_id TEXT PRIMARY KEY, candidate_version INTEGER NOT NULL, baseline_version INTEGER NOT NULL,
        status TEXT NOT NULL, min_steps INTEGER NOT NULL, max_steps INTEGER NOT NULL,
        max_watermark_span_ms INTEGER NOT NULL, created_at_ms INTEGER NOT NULL, updated_at_ms INTEGER NOT NULL,
        decision TEXT NOT NULL DEFAULT '', decision_reason TEXT NOT NULL DEFAULT '')""",
    """CREATE TABLE IF NOT EXISTS shadow_batches (
        trial_id TEXT NOT NULL, seq INTEGER NOT NULL, commit_key TEXT NOT NULL,
        candidate_version INTEGER NOT NULL, watermark_ms INTEGER NOT NULL, payload_digest TEXT NOT NULL,
        batch_count INTEGER NOT NULL, active_count INTEGER NOT NULL, replay_status TEXT NOT NULL,
        committed_at_ms INTEGER NOT NULL, PRIMARY KEY (trial_id, commit_key))""",
    """CREATE TABLE IF NOT EXISTS shadow_checkpoints (
        trial_id TEXT NOT NULL, tank_id TEXT NOT NULL, candidate_version INTEGER NOT NULL,
        state_version INTEGER NOT NULL, watermark_ms INTEGER NOT NULL, active_count INTEGER NOT NULL,
        masked_count INTEGER NOT NULL, mean_cd TEXT NOT NULL, std_cd TEXT NOT NULL, grad_norm TEXT NOT NULL,
        burn_quarantined INTEGER NOT NULL, pinhole_count INTEGER NOT NULL, accum_json TEXT NOT NULL,
        updated_at_ms INTEGER NOT NULL, PRIMARY KEY (trial_id, tank_id))""",
    "CREATE INDEX IF NOT EXISTS idx_shadow_batches_trial ON shadow_batches(trial_id, seq)",
    "CREATE INDEX IF NOT EXISTS idx_shadow_ckpts_trial ON shadow_checkpoints(trial_id, tank_id)",
)

_VALID_RULE_STATUSES = ("ACTIVE", "SHADOW", "RETIRED")


def _now_ms() -> int:
    return int(time.time() * 1000)


def compute_rule_content_digest(
    *, target_cd_ma: float, max_cd_delta: float, burn_threshold: float,
    max_grad_norm: float, learning_rate: float,
) -> str:
    """Canonical SHA-256 digest of the tunable recipe content (version-independent)."""
    canonical = "|".join(
        f"{float(value):.12g}"
        for value in (target_cd_ma, max_cd_delta, burn_threshold, max_grad_norm, learning_rate)
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


class RectifierCheckpointStore:
    """Thread-safe SQLite WAL store for rule versions, commits, and tank checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self._db_path, timeout=5.0, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute("PRAGMA foreign_keys=ON")
        with self._write_tx() as cur:
            for stmt in _SCHEMA_STMTS:
                cur.execute(stmt)
            self._migrate_rule_columns(cur)
            row = cur.execute("SELECT COUNT(*) AS cnt FROM bath_rule_versions").fetchone()
            if row is not None and int(row["cnt"]) == 0:
                default_digest = compute_rule_content_digest(
                    target_cd_ma=100_000_000.0, max_cd_delta=50.0, burn_threshold=3.2,
                    max_grad_norm=2.0, learning_rate=0.25,
                )
                cur.execute(
                    "INSERT INTO bath_rule_versions (rule_version, target_cd_ma, max_cd_delta, burn_threshold,"
                    " max_grad_norm, learning_rate, status, created_at_ms, note, content_digest)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (1, 100_000_000.0, 50.0, 3.2, 2.0, 0.25, "ACTIVE", _now_ms(),
                     "default bath recipe", default_digest),
                )

    @staticmethod
    def _migrate_rule_columns(cur: sqlite3.Cursor) -> None:
        existing = {str(r["name"]) for r in cur.execute("PRAGMA table_info(bath_rule_versions)").fetchall()}
        if "content_digest" not in existing:
            cur.execute("ALTER TABLE bath_rule_versions ADD COLUMN content_digest TEXT NOT NULL DEFAULT ''")
        # Backfill digests for rows written by pre-shadow builds so identical
        # re-publication stays idempotent instead of colliding with the empty
        # migration default.
        legacy_rows = cur.execute(
            "SELECT rule_version, target_cd_ma, max_cd_delta, burn_threshold,"
            " max_grad_norm, learning_rate FROM bath_rule_versions"
            " WHERE content_digest IS NULL OR content_digest = ''"
        ).fetchall()
        for row in legacy_rows:
            digest = compute_rule_content_digest(
                target_cd_ma=float(row["target_cd_ma"]),
                max_cd_delta=float(row["max_cd_delta"]),
                burn_threshold=float(row["burn_threshold"]),
                max_grad_norm=float(row["max_grad_norm"]),
                learning_rate=float(row["learning_rate"]),
            )
            cur.execute(
                "UPDATE bath_rule_versions SET content_digest=? WHERE rule_version=?",
                (digest, int(row["rule_version"])),
            )

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                yield cur
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]) if row is not None else "unknown"

    @staticmethod
    def _to_rule(r: sqlite3.Row) -> BathRuleVersion:
        keys = r.keys()
        return BathRuleVersion(
            int(r["rule_version"]), float(r["target_cd_ma"]), float(r["max_cd_delta"]),
            float(r["burn_threshold"]), float(r["max_grad_norm"]), float(r["learning_rate"]),
            str(r["status"]), int(r["created_at_ms"]), str(r["note"]),
            str(r["content_digest"]) if "content_digest" in keys else "",
        )

    @staticmethod
    def _to_ckpt(r: sqlite3.Row) -> TankCheckpointRecord:
        return TankCheckpointRecord(
            str(r["tank_id"]), int(r["rule_version"]), int(r["state_version"]),
            int(r["watermark_ms"]), int(r["active_count"]), int(r["masked_count"]),
            str(r["mean_cd"]), str(r["std_cd"]), str(r["grad_norm"]), int(r["burn_quarantined"]),
            TankCellAccumulator.from_dict(json.loads(str(r["accum_json"]))), int(r["updated_at_ms"]),
        )

    @staticmethod
    def _to_shadow_ckpt(r: sqlite3.Row) -> ShadowCheckpointRecord:
        return ShadowCheckpointRecord(
            str(r["trial_id"]), str(r["tank_id"]), int(r["candidate_version"]),
            int(r["state_version"]), int(r["watermark_ms"]), int(r["active_count"]),
            int(r["masked_count"]), str(r["mean_cd"]), str(r["std_cd"]), str(r["grad_norm"]),
            int(r["burn_quarantined"]), int(r["pinhole_count"]),
            TankCellAccumulator.from_dict(json.loads(str(r["accum_json"]))), int(r["updated_at_ms"]),
        )

    @staticmethod
    def _to_commit(r: sqlite3.Row) -> JigCommitRecord:
        return JigCommitRecord(
            str(r["commit_key"]), str(r["tank_id"]), int(r["rule_version"]), int(r["watermark_ms"]),
            int(r["sample_count"]), int(r["active_count"]), str(r["payload_digest"]),
            str(r["status"]), bool(int(r["retracted"])), int(r["committed_at_ms"]),
        )

    @staticmethod
    def _to_shadow_batch(r: sqlite3.Row) -> ShadowBatchRecord:
        return ShadowBatchRecord(
            int(r["seq"]), str(r["trial_id"]), str(r["commit_key"]), int(r["candidate_version"]),
            int(r["watermark_ms"]), str(r["payload_digest"]), int(r["batch_count"]),
            int(r["active_count"]), str(r["replay_status"]), int(r["committed_at_ms"]),
        )

    @staticmethod
    def _to_shadow_trial(r: sqlite3.Row) -> ShadowTrialRecord:
        return ShadowTrialRecord(
            str(r["trial_id"]), int(r["candidate_version"]), int(r["baseline_version"]),
            str(r["status"]), int(r["min_steps"]), int(r["max_steps"]),
            int(r["max_watermark_span_ms"]), int(r["created_at_ms"]), int(r["updated_at_ms"]),
            str(r["decision"]), str(r["decision_reason"]),
        )

    def _fetch_ckpt_row(self, cur: sqlite3.Cursor, tank_id: str, rule_version: int) -> sqlite3.Row | None:
        return cur.execute("SELECT * FROM tank_checkpoints WHERE tank_id=? AND rule_version=?", (tank_id, rule_version)).fetchone()

    def get_active_rule(self) -> BathRuleVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM bath_rule_versions WHERE status='ACTIVE' ORDER BY rule_version DESC LIMIT 1").fetchone()
            if row is None:
                raise RuleVersionNotFoundError("No ACTIVE bath_rule_versions entry found")
            return self._to_rule(row)

    def get_rule(self, rule_version: int) -> BathRuleVersion | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM bath_rule_versions WHERE rule_version=?", (rule_version,)
            ).fetchone()
            return self._to_rule(row) if row is not None else None

    def list_rule_versions(self) -> tuple[BathRuleVersion, ...]:
        with self._lock:
            return tuple(self._to_rule(r) for r in self._conn.execute("SELECT * FROM bath_rule_versions ORDER BY rule_version ASC").fetchall())

    def register_rule_version(
        self, *, rule_version: int, target_cd_ma: float, max_cd_delta: float,
        burn_threshold: float, max_grad_norm: float, learning_rate: float, activate: bool = True,
        note: str = "", shadow: bool = False,
    ) -> BathRuleVersion:
        """Backward-compatible publish wrapper returning the (possibly pre-existing) rule row."""
        return self.register_rule_version_idempotent(
            rule_version=rule_version, target_cd_ma=target_cd_ma, max_cd_delta=max_cd_delta,
            burn_threshold=burn_threshold, max_grad_norm=max_grad_norm, learning_rate=learning_rate,
            activate=activate, note=note, shadow=shadow,
        ).rule

    def register_rule_version_idempotent(
        self, *, rule_version: int, target_cd_ma: float, max_cd_delta: float = 50.0,
        burn_threshold: float = 3.2, max_grad_norm: float = 2.0, learning_rate: float = 0.25,
        activate: bool = True, note: str = "", shadow: bool = False,
    ) -> RuleRegistrationOutcome:
        """Publish a recipe version; identical re-publish is idempotent, content drift is rejected."""
        if rule_version <= 0:
            raise ValueError("rule_version must be positive")
        status = "SHADOW" if shadow else ("ACTIVE" if activate else "RETIRED")
        if status not in _VALID_RULE_STATUSES:
            raise ValueError(f"invalid rule status: {status}")
        digest = compute_rule_content_digest(
            target_cd_ma=target_cd_ma, max_cd_delta=max_cd_delta, burn_threshold=burn_threshold,
            max_grad_norm=max_grad_norm, learning_rate=learning_rate,
        )
        now_ms = _now_ms()
        with self._write_tx() as cur:
            existing = cur.execute(
                "SELECT * FROM bath_rule_versions WHERE rule_version=?", (rule_version,)
            ).fetchone()
            if existing is not None:
                if str(existing["content_digest"]) != digest:
                    raise RuleVersionConflictError(
                        f"rule_version={rule_version} already published with a different content_digest"
                    )
                if status == "ACTIVE" and str(existing["status"]) != "ACTIVE":
                    cur.execute("UPDATE bath_rule_versions SET status='RETIRED' WHERE status='ACTIVE'")
                    cur.execute(
                        "UPDATE bath_rule_versions SET status='ACTIVE', note=? WHERE rule_version=?",
                        (note or str(existing["note"]), rule_version),
                    )
                    existing = cur.execute(
                        "SELECT * FROM bath_rule_versions WHERE rule_version=?", (rule_version,)
                    ).fetchone()
                assert existing is not None
                return RuleRegistrationOutcome(rule_version, False, True, self._to_rule(existing))

            if status == "ACTIVE":
                cur.execute("UPDATE bath_rule_versions SET status='RETIRED' WHERE status='ACTIVE'")
            cur.execute(
                "INSERT INTO bath_rule_versions (rule_version, target_cd_ma, max_cd_delta, burn_threshold,"
                " max_grad_norm, learning_rate, status, created_at_ms, note, content_digest)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (rule_version, target_cd_ma, max_cd_delta, burn_threshold, max_grad_norm,
                 learning_rate, status, now_ms, note, digest),
            )
            row = cur.execute(
                "SELECT * FROM bath_rule_versions WHERE rule_version=?", (rule_version,)
            ).fetchone()
            assert row is not None
            return RuleRegistrationOutcome(rule_version, True, False, self._to_rule(row))

    def rollback_rule_version(self, target_version: int) -> RollbackOutcome:
        with self._write_tx() as cur:
            prev_row = cur.execute("SELECT rule_version FROM bath_rule_versions WHERE status='ACTIVE' LIMIT 1").fetchone()
            prev_ver = int(prev_row["rule_version"]) if prev_row is not None else 0
            if cur.execute("SELECT 1 FROM bath_rule_versions WHERE rule_version=?", (target_version,)).fetchone() is None:
                raise RuleVersionNotFoundError(f"Unknown bath_rule_versions id: {target_version}")
            cur.execute("UPDATE bath_rule_versions SET status='RETIRED' WHERE status='ACTIVE'")
            cur.execute("UPDATE bath_rule_versions SET status='ACTIVE' WHERE rule_version=?", (target_version,))
            iso = cur.execute("SELECT COUNT(*) AS cnt FROM tank_checkpoints WHERE rule_version!=?", (target_version,)).fetchone()
            active_row = cur.execute("SELECT * FROM bath_rule_versions WHERE rule_version=?", (target_version,)).fetchone()
            assert active_row is not None
            return RollbackOutcome(prev_ver, target_version, self._to_rule(active_row), int(iso["cnt"]) if iso else 0)

    def get_checkpoint(self, tank_id: str, rule_version: int | None = None) -> TankCheckpointRecord | None:
        ver = rule_version if rule_version is not None else self.get_active_rule().rule_version
        with self._lock:
            row = self._conn.execute("SELECT * FROM tank_checkpoints WHERE tank_id=? AND rule_version=?", (tank_id, ver)).fetchone()
            return self._to_ckpt(row) if row is not None else None

    def list_checkpoints(self, rule_version: int | None = None) -> tuple[TankCheckpointRecord, ...]:
        ver = rule_version if rule_version is not None else self.get_active_rule().rule_version
        with self._lock:
            return tuple(self._to_ckpt(r) for r in self._conn.execute("SELECT * FROM tank_checkpoints WHERE rule_version=? ORDER BY tank_id ASC", (ver,)).fetchall())

    def list_commits(self, limit: int = 50) -> tuple[JigCommitRecord, ...]:
        with self._lock:
            return tuple(self._to_commit(r) for r in self._conn.execute("SELECT * FROM jig_commits ORDER BY committed_at_ms DESC, commit_key DESC LIMIT ?", (max(1, limit),)).fetchall())

    def commit_tank_batch(
        self, *, commit_key: str, tank_id: str, rule_version: int, watermark_ms: int, sample_count: int,
        payload_digest: str, delta_accum: TankCellAccumulator, grad_update: RectifierStepUpdate,
        burn_report: TankBurnReport, expected_state_version: int | None = None,
    ) -> CommitOutcome:
        now_ms = _now_ms()
        with self._write_tx() as cur:
            existing = cur.execute("SELECT * FROM jig_commits WHERE commit_key=?", (commit_key,)).fetchone()
            if existing is not None:
                if str(existing["payload_digest"]) != payload_digest:
                    raise CommitConflictError(f"commit_key={commit_key} replayed with mismatched payload_digest")
                ckpt_row = self._fetch_ckpt_row(cur, tank_id, int(existing["rule_version"]))
                if ckpt_row is None:
                    raise CheckpointStoreError("Checkpoint missing for idempotent commit")
                return CommitOutcome(commit_key, True, self._to_ckpt(ckpt_row))

            ckpt_row = self._fetch_ckpt_row(cur, tank_id, rule_version)
            current_ver = int(ckpt_row["state_version"]) if ckpt_row is not None else 0
            if expected_state_version is not None and current_ver != expected_state_version:
                raise OptimisticLockError(f"Optimistic lock mismatch for {tank_id}@v{rule_version}: expected={expected_state_version}, actual={current_ver}")

            base_acc = empty_accumulator(tank_id, rule_version) if ckpt_row is None else TankCellAccumulator.from_dict(json.loads(str(ckpt_row["accum_json"])))
            merged = merge_accumulators(base_acc, delta_accum)
            summary = summarize_accumulator(merged)
            prev_q = int(ckpt_row["burn_quarantined"]) if ckpt_row is not None else 0
            prev_wm = int(ckpt_row["watermark_ms"]) if ckpt_row is not None else 0

            cur.execute(
                "INSERT INTO jig_commits (commit_key, tank_id, rule_version, watermark_ms, sample_count,"
                " active_count, payload_digest, status, retracted, delta_accum_json, committed_at_ms)"
                " VALUES (?,?,?,?,?,?,?,?,0,?,?)",
                (commit_key, tank_id, rule_version, watermark_ms, sample_count, delta_accum.active_count,
                 payload_digest, "COMMITTED", json.dumps(delta_accum.to_dict(), sort_keys=True), now_ms),
            )
            cur.execute(
                """INSERT INTO tank_checkpoints VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(tank_id, rule_version) DO UPDATE SET state_version=excluded.state_version,
                   watermark_ms=excluded.watermark_ms, active_count=excluded.active_count, masked_count=excluded.masked_count,
                   mean_cd=excluded.mean_cd, std_cd=excluded.std_cd, grad_norm=excluded.grad_norm,
                   burn_quarantined=excluded.burn_quarantined, accum_json=excluded.accum_json, updated_at_ms=excluded.updated_at_ms""",
                (tank_id, rule_version, current_ver + 1, max(prev_wm, watermark_ms), merged.active_count,
                 merged.masked_count, summary.mean_cd_str, summary.std_cd_str, f"{grad_update.grad_norm:.12f}",
                 prev_q + burn_report.quarantined_count, json.dumps(merged.to_dict(), sort_keys=True), now_ms),
            )
            saved = self._fetch_ckpt_row(cur, tank_id, rule_version)
            assert saved is not None
            return CommitOutcome(commit_key, False, self._to_ckpt(saved))

    def retract_commit(self, commit_key: str) -> TankCheckpointRecord:
        now_ms = _now_ms()
        with self._write_tx() as cur:
            row = cur.execute("SELECT * FROM jig_commits WHERE commit_key=?", (commit_key,)).fetchone()
            if row is None or int(row["retracted"]) == 1:
                raise CommitNotFoundError(f"Commit {commit_key} not found or already retracted")
            tank_id, rule_ver = str(row["tank_id"]), int(row["rule_version"])
            ckpt_row = self._fetch_ckpt_row(cur, tank_id, rule_ver)
            if ckpt_row is None:
                raise CheckpointStoreError(f"Checkpoint missing for {tank_id}@v{rule_ver}")
            updated_acc = retract_accumulator(
                TankCellAccumulator.from_dict(json.loads(str(ckpt_row["accum_json"]))),
                TankCellAccumulator.from_dict(json.loads(str(row["delta_accum_json"]))),
            )
            summary = summarize_accumulator(updated_acc)
            cur.execute("UPDATE jig_commits SET retracted=1, status='RETRACTED' WHERE commit_key=?", (commit_key,))
            cur.execute(
                "UPDATE tank_checkpoints SET state_version=?, active_count=?, masked_count=?, mean_cd=?, std_cd=?, accum_json=?, updated_at_ms=? WHERE tank_id=? AND rule_version=?",
                (int(ckpt_row["state_version"]) + 1, updated_acc.active_count, updated_acc.masked_count,
                 summary.mean_cd_str, summary.std_cd_str, json.dumps(updated_acc.to_dict(), sort_keys=True), now_ms, tank_id, rule_ver),
            )
            saved = self._fetch_ckpt_row(cur, tank_id, rule_ver)
            assert saved is not None
            return self._to_ckpt(saved)

    # ------------------------------------------------------------------
    # Shadow canary trial lifecycle (Hook B): independent tables, never
    # touching production ACTIVE rule or tank_checkpoints rows.
    # ------------------------------------------------------------------
    def create_shadow_trial(
        self, *, trial_id: str, candidate_version: int, baseline_version: int,
        min_steps: int, max_steps: int, max_watermark_span_ms: int,
    ) -> ShadowTrialRecord:
        if not trial_id or not isinstance(trial_id, str):
            raise ValueError("trial_id must be a non-empty string")
        if min_steps <= 0 or max_steps < min_steps or max_watermark_span_ms <= 0:
            raise ValueError("shadow pacing window requires 0 < min_steps <= max_steps and positive span")
        now_ms = _now_ms()
        with self._write_tx() as cur:
            if cur.execute("SELECT 1 FROM shadow_trials WHERE trial_id=?", (trial_id,)).fetchone() is not None:
                raise ShadowTrialConflictError(f"shadow trial {trial_id} already exists")
            candidate = cur.execute(
                "SELECT * FROM bath_rule_versions WHERE rule_version=?", (candidate_version,)
            ).fetchone()
            if candidate is None:
                raise RuleVersionNotFoundError(f"Unknown candidate rule_version: {candidate_version}")
            if str(candidate["status"]) != "SHADOW":
                raise ShadowTrialConflictError(
                    f"candidate rule_version={candidate_version} must be SHADOW, got {candidate['status']}"
                )
            if cur.execute(
                "SELECT 1 FROM bath_rule_versions WHERE rule_version=?", (baseline_version,)
            ).fetchone() is None:
                raise RuleVersionNotFoundError(f"Unknown baseline rule_version: {baseline_version}")
            open_row = cur.execute(
                "SELECT trial_id FROM shadow_trials WHERE candidate_version=? AND status='OPEN' LIMIT 1",
                (candidate_version,),
            ).fetchone()
            if open_row is not None:
                raise ShadowTrialConflictError(
                    f"candidate rule_version={candidate_version} already has OPEN trial {open_row['trial_id']}"
                )
            cur.execute(
                "INSERT INTO shadow_trials (trial_id, candidate_version, baseline_version, status, min_steps,"
                " max_steps, max_watermark_span_ms, created_at_ms, updated_at_ms, decision, decision_reason)"
                " VALUES (?,?,?,?,?,?,?,?,?,'','')",
                (trial_id, candidate_version, baseline_version, "OPEN", min_steps, max_steps,
                 max_watermark_span_ms, now_ms, now_ms),
            )
            row = cur.execute("SELECT * FROM shadow_trials WHERE trial_id=?", (trial_id,)).fetchone()
            assert row is not None
            return self._to_shadow_trial(row)

    def get_shadow_trial(self, trial_id: str) -> ShadowTrialRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM shadow_trials WHERE trial_id=?", (trial_id,)
            ).fetchone()
            return self._to_shadow_trial(row) if row is not None else None

    def list_shadow_trials(self) -> tuple[ShadowTrialRecord, ...]:
        with self._lock:
            return tuple(
                self._to_shadow_trial(r)
                for r in self._conn.execute(
                    "SELECT * FROM shadow_trials ORDER BY created_at_ms ASC, trial_id ASC"
                ).fetchall()
            )

    def list_shadow_batches(self, trial_id: str) -> tuple[ShadowBatchRecord, ...]:
        with self._lock:
            return tuple(
                self._to_shadow_batch(r)
                for r in self._conn.execute(
                    "SELECT * FROM shadow_batches WHERE trial_id=? ORDER BY seq ASC", (trial_id,)
                ).fetchall()
            )

    def list_shadow_checkpoints(self, trial_id: str) -> tuple[ShadowCheckpointRecord, ...]:
        with self._lock:
            return tuple(
                self._to_shadow_ckpt(r)
                for r in self._conn.execute(
                    "SELECT * FROM shadow_checkpoints WHERE trial_id=? ORDER BY tank_id ASC", (trial_id,)
                ).fetchall()
            )

    def get_shadow_checkpoint(self, trial_id: str, tank_id: str) -> ShadowCheckpointRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM shadow_checkpoints WHERE trial_id=? AND tank_id=?", (trial_id, tank_id)
            ).fetchone()
            return self._to_shadow_ckpt(row) if row is not None else None

    def commit_shadow_batch(
        self, *, trial_id: str, commit_key: str, watermark_ms: int, payload_digest: str,
        batch_count: int, active_count: int, tank_deltas: dict[str, dict[str, Any]],
    ) -> ShadowCommitOutcome:
        """Idempotently append one replayed batch to a shadow trial's independent ledger."""
        now_ms = _now_ms()
        with self._write_tx() as cur:
            trial = cur.execute(
                "SELECT * FROM shadow_trials WHERE trial_id=?", (trial_id,)
            ).fetchone()
            if trial is None:
                raise ShadowTrialConflictError(f"unknown shadow trial: {trial_id}")
            if str(trial["status"]) != "OPEN":
                raise ShadowTrialConflictError(
                    f"shadow trial {trial_id} is {trial['status']} and no longer accepts batches"
                )
            candidate_version = int(trial["candidate_version"])
            existing = cur.execute(
                "SELECT * FROM shadow_batches WHERE trial_id=? AND commit_key=?", (trial_id, commit_key)
            ).fetchone()
            if existing is not None:
                if str(existing["payload_digest"]) != payload_digest:
                    raise CommitConflictError(
                        f"shadow commit_key={commit_key} replayed with mismatched payload_digest"
                    )
                ckpts = tuple(
                    self._to_shadow_ckpt(r)
                    for r in cur.execute(
                        "SELECT * FROM shadow_checkpoints WHERE trial_id=? ORDER BY tank_id ASC", (trial_id,)
                    ).fetchall()
                )
                return ShadowCommitOutcome(trial_id, commit_key, int(existing["seq"]), True, ckpts)

            seq_row = cur.execute(
                "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM shadow_batches WHERE trial_id=?", (trial_id,)
            ).fetchone()
            next_seq = int(seq_row["max_seq"]) + 1 if seq_row is not None else 1
            cur.execute(
                "INSERT INTO shadow_batches (trial_id, seq, commit_key, candidate_version, watermark_ms,"
                " payload_digest, batch_count, active_count, replay_status, committed_at_ms)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (trial_id, next_seq, commit_key, candidate_version, watermark_ms, payload_digest,
                 batch_count, active_count, "COMMITTED", now_ms),
            )
            for tank_id in sorted(tank_deltas):
                delta = tank_deltas[tank_id]
                delta_accum: TankCellAccumulator = delta["delta_accum"]
                grad_update: RectifierStepUpdate = delta["grad_update"]
                burn_report: TankBurnReport = delta["burn_report"]
                prev_row = cur.execute(
                    "SELECT * FROM shadow_checkpoints WHERE trial_id=? AND tank_id=?", (trial_id, tank_id)
                ).fetchone()
                if prev_row is None:
                    base_acc = empty_accumulator(tank_id, candidate_version)
                    state_version, prev_wm, prev_q, prev_pin = 0, 0, 0, 0
                else:
                    base_acc = TankCellAccumulator.from_dict(json.loads(str(prev_row["accum_json"])))
                    state_version = int(prev_row["state_version"])
                    prev_wm = int(prev_row["watermark_ms"])
                    prev_q = int(prev_row["burn_quarantined"])
                    prev_pin = int(prev_row["pinhole_count"])
                merged = merge_accumulators(base_acc, delta_accum)
                summary = summarize_accumulator(merged)
                cur.execute(
                    """INSERT INTO shadow_checkpoints (trial_id, tank_id, candidate_version, state_version,
                       watermark_ms, active_count, masked_count, mean_cd, std_cd, grad_norm,
                       burn_quarantined, pinhole_count, accum_json, updated_at_ms)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(trial_id, tank_id) DO UPDATE SET state_version=excluded.state_version,
                       watermark_ms=excluded.watermark_ms, active_count=excluded.active_count,
                       masked_count=excluded.masked_count, mean_cd=excluded.mean_cd,
                       std_cd=excluded.std_cd, grad_norm=excluded.grad_norm,
                       burn_quarantined=excluded.burn_quarantined, pinhole_count=excluded.pinhole_count,
                       accum_json=excluded.accum_json, updated_at_ms=excluded.updated_at_ms""",
                    (trial_id, tank_id, candidate_version, state_version + 1,
                     max(prev_wm, watermark_ms), merged.active_count, merged.masked_count,
                     summary.mean_cd_str, summary.std_cd_str, f"{grad_update.grad_norm:.12f}",
                     prev_q + burn_report.quarantined_count, prev_pin + burn_report.pinhole_count,
                     json.dumps(merged.to_dict(), sort_keys=True), now_ms),
                )
            cur.execute(
                "UPDATE shadow_trials SET updated_at_ms=? WHERE trial_id=?", (now_ms, trial_id)
            )
            ckpts = tuple(
                self._to_shadow_ckpt(r)
                for r in cur.execute(
                    "SELECT * FROM shadow_checkpoints WHERE trial_id=? ORDER BY tank_id ASC", (trial_id,)
                ).fetchall()
            )
            return ShadowCommitOutcome(trial_id, commit_key, next_seq, False, ckpts)

    def resolve_shadow_trial(
        self, *, trial_id: str, status: str, decision: str, reason: str
    ) -> ShadowTrialRecord:
        if status not in ("PROMOTED", "ABORTED"):
            raise ValueError("shadow trial resolution status must be PROMOTED or ABORTED")
        now_ms = _now_ms()
        with self._write_tx() as cur:
            row = cur.execute("SELECT * FROM shadow_trials WHERE trial_id=?", (trial_id,)).fetchone()
            if row is None:
                raise ShadowTrialConflictError(f"unknown shadow trial: {trial_id}")
            if str(row["status"]) != "OPEN":
                raise ShadowTrialConflictError(
                    f"shadow trial {trial_id} already resolved as {row['status']}"
                )
            cur.execute(
                "UPDATE shadow_trials SET status=?, decision=?, decision_reason=?, updated_at_ms=? WHERE trial_id=?",
                (status, decision, reason, now_ms, trial_id),
            )
            saved = cur.execute("SELECT * FROM shadow_trials WHERE trial_id=?", (trial_id,)).fetchone()
            assert saved is not None
            return self._to_shadow_trial(saved)

    def promote_shadow_candidate(self, *, trial_id: str, reason: str) -> RollbackOutcome:
        """Atomically promote a validated SHADOW recipe to the sole ACTIVE version."""
        with self._write_tx() as cur:
            trial = cur.execute(
                "SELECT * FROM shadow_trials WHERE trial_id=?", (trial_id,)
            ).fetchone()
            if trial is None:
                raise ShadowTrialConflictError(f"unknown shadow trial: {trial_id}")
            if str(trial["status"]) != "OPEN":
                raise ShadowTrialConflictError(
                    f"shadow trial {trial_id} already resolved as {trial['status']}"
                )
            candidate_version = int(trial["candidate_version"])
            candidate = cur.execute(
                "SELECT * FROM bath_rule_versions WHERE rule_version=?", (candidate_version,)
            ).fetchone()
            if candidate is None or str(candidate["status"]) != "SHADOW":
                raise ShadowTrialConflictError(
                    f"candidate rule_version={candidate_version} is no longer SHADOW"
                )
            prev_row = cur.execute(
                "SELECT rule_version FROM bath_rule_versions WHERE status='ACTIVE' LIMIT 1"
            ).fetchone()
            prev_ver = int(prev_row["rule_version"]) if prev_row is not None else 0
            cur.execute("UPDATE bath_rule_versions SET status='RETIRED' WHERE status='ACTIVE'")
            cur.execute(
                "UPDATE bath_rule_versions SET status='ACTIVE' WHERE rule_version=?",
                (candidate_version,),
            )
            now_ms = _now_ms()
            cur.execute(
                "UPDATE shadow_trials SET status='PROMOTED', decision='PROMOTE', decision_reason=?,"
                " updated_at_ms=? WHERE trial_id=?",
                (reason, now_ms, trial_id),
            )
            iso = cur.execute(
                "SELECT COUNT(*) AS cnt FROM tank_checkpoints WHERE rule_version!=?",
                (candidate_version,),
            ).fetchone()
            active_row = cur.execute(
                "SELECT * FROM bath_rule_versions WHERE rule_version=?", (candidate_version,)
            ).fetchone()
            assert active_row is not None
            return RollbackOutcome(
                prev_ver, candidate_version, self._to_rule(active_row),
                int(iso["cnt"]) if iso else 0,
            )
