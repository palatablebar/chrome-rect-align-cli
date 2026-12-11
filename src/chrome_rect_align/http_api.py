"""Pure-stdlib ThreadingHTTPServer and direct testable HTTP API router."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .anode_jig_loader import JigCurrentSample
from .rectifier_ckpt_db import (
    CommitConflictError,
    CommitNotFoundError,
    OptimisticLockError,
    RuleVersionConflictError,
    RuleVersionNotFoundError,
    ShadowTrialConflictError,
)
from .shadow_canary import ShadowPacingPolicy
from .workflow import PlatingAlignmentWorkflow

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service health and active rule version"},
    {"method": "GET", "path": "/routes", "description": "List all registered HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/plating/jigs", "description": "Ingest and align jig current-density micro-batch"},
    {"method": "GET", "path": "/api/v1/plating/state", "description": "Query active rule version and tank checkpoints"},
    {"method": "GET", "path": "/api/v1/plating/audit", "description": "Query recent jig_commits ledger and quarantine summary"},
    {"method": "POST", "path": "/api/v1/plating/rollback", "description": "Switch or rollback active bath_rule_versions"},
    {"method": "POST", "path": "/api/v1/plating/retract", "description": "Retract a late or faulty jig commit"},
    {"method": "POST", "path": "/api/v1/plating/shadow/trials", "description": "Open an isolated pre-production shadow recipe trial"},
    {"method": "POST", "path": "/api/v1/plating/shadow/replay", "description": "Replay a jig batch into a shadow trial without affecting production"},
    {"method": "GET", "path": "/api/v1/plating/shadow/verdict", "description": "Get pacing arbiter verdict and quality-gate evidence for a trial"},
    {"method": "GET", "path": "/api/v1/plating/shadow/evidence", "description": "Get full restart-safe shadow trial evidence snapshot"},
    {"method": "POST", "path": "/api/v1/plating/shadow/promote", "description": "Promote (or abort) a shadow candidate after arbitration"},
)


class PlatingHttpRouter:
    """Framework-free JSON request dispatcher testable without network sockets."""

    def __init__(self, workflow: PlatingAlignmentWorkflow) -> None:
        self._workflow = workflow

    @property
    def workflow(self) -> PlatingAlignmentWorkflow:
        return self._workflow

    def dispatch(
        self, method: str, raw_path: str, body: bytes | dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        """Route one HTTP request and return (status_code, json_dict)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        m = method.upper()

        if m == "GET" and path == "/healthz":
            return HTTPStatus.OK.value, {
                "status": "ok",
                "service": "chrome_rect_align",
                "active_rule_version": self._workflow.active_rule.rule_version,
            }
        if m == "GET" and path == "/routes":
            return HTTPStatus.OK.value, {"routes": list(REGISTERED_ROUTES)}
        if m == "GET" and path == "/api/v1/plating/state":
            return HTTPStatus.OK.value, self._workflow.get_state_snapshot()
        if m == "GET" and path == "/api/v1/plating/audit":
            try:
                limit = max(1, min(200, int(query.get("limit", ["30"])[0])))
            except ValueError:
                return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_limit"}
            return HTTPStatus.OK.value, self._workflow.get_audit_snapshot(limit=limit)
        if m == "POST" and path == "/api/v1/plating/jigs":
            return self._handle_post_jigs(body)
        if m == "POST" and path == "/api/v1/plating/rollback":
            return self._handle_post_rollback(body)
        if m == "POST" and path == "/api/v1/plating/retract":
            return self._handle_post_retract(body)
        if m == "POST" and path == "/api/v1/plating/shadow/trials":
            return self._handle_shadow_start(body)
        if m == "POST" and path == "/api/v1/plating/shadow/replay":
            return self._handle_shadow_replay(body)
        if m == "GET" and path == "/api/v1/plating/shadow/verdict":
            return self._handle_shadow_verdict(query)
        if m == "GET" and path == "/api/v1/plating/shadow/evidence":
            return self._handle_shadow_evidence(query)
        if m == "POST" and path == "/api/v1/plating/shadow/promote":
            return self._handle_shadow_promote(body)
        return HTTPStatus.NOT_FOUND.value, {"error": "not_found", "method": m, "path": path}

    @staticmethod
    def _parse_json_body(body: bytes | dict[str, Any] | None) -> tuple[dict[str, Any] | None, str | None]:
        if isinstance(body, dict):
            return body, None
        if not body:
            return None, "empty_body"
        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, f"invalid_json: {exc}"
        return (decoded, None) if isinstance(decoded, dict) else (None, "json_object_required")

    def _handle_post_jigs(self, body: bytes | dict[str, Any] | None) -> tuple[int, dict[str, Any]]:
        payload, err = self._parse_json_body(body)
        if err is not None or payload is None:
            return HTTPStatus.BAD_REQUEST.value, {"error": err or "invalid_body"}
        raw_samples = payload.get("samples")
        if not isinstance(raw_samples, list):
            return HTTPStatus.BAD_REQUEST.value, {"error": "samples_list_required"}
        try:
            samples = [JigCurrentSample.from_dict(item) for item in raw_samples]
            exp_raw = payload.get("expected_state_versions")
            exp_vers = {str(k): int(v) for k, v in exp_raw.items()} if isinstance(exp_raw, dict) else None
            outcome = self._workflow.align_batch(
                samples,
                watermark_ms=int(payload.get("watermark_ms", 1_700_000_100_000)),
                commit_key=None if payload.get("commit_key") is None else str(payload["commit_key"]),
                expected_state_versions=exp_vers,
            )
            return HTTPStatus.OK.value, outcome.to_dict()
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_payload", "detail": str(exc)}
        except (OptimisticLockError, CommitConflictError) as exc:
            return HTTPStatus.CONFLICT.value, {"error": "conflict", "detail": str(exc)}

    def _handle_post_rollback(self, body: bytes | dict[str, Any] | None) -> tuple[int, dict[str, Any]]:
        payload, err = self._parse_json_body(body)
        if err is not None or payload is None:
            return HTTPStatus.BAD_REQUEST.value, {"error": err or "invalid_body"}
        if isinstance(payload.get("register"), dict):
            reg = payload["register"]
            try:
                self._workflow.register_rule(
                    rule_version=int(reg["rule_version"]), target_cd_ma=float(reg["target_cd_ma"]),
                    max_cd_delta=float(reg.get("max_cd_delta", 50.0)),
                    burn_threshold=float(reg.get("burn_threshold", 3.2)),
                    max_grad_norm=float(reg.get("max_grad_norm", 2.0)),
                    learning_rate=float(reg.get("learning_rate", 0.25)),
                    activate=bool(reg.get("activate", True)), note=str(reg.get("note", "")),
                    shadow=bool(reg.get("shadow", False)),
                )
            except RuleVersionConflictError as exc:
                return HTTPStatus.CONFLICT.value, {"error": "rule_version_conflict", "detail": str(exc)}
            except (KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_rule", "detail": str(exc)}
        if "target_version" not in payload:
            return HTTPStatus.OK.value, {
                "active_version": self._workflow.active_rule.rule_version,
                "active_rule": self._workflow.active_rule.to_dict(),
            }
        try:
            return HTTPStatus.OK.value, self._workflow.rollback_rule(int(payload["target_version"]))
        except (TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_version", "detail": str(exc)}
        except RuleVersionNotFoundError as exc:
            return HTTPStatus.NOT_FOUND.value, {"error": "rule_not_found", "detail": str(exc)}

    @staticmethod
    def _pacing_policy(payload: dict[str, Any]) -> ShadowPacingPolicy | None:
        raw = payload.get("pacing")
        if not isinstance(raw, dict):
            return None
        return ShadowPacingPolicy(
            min_steps=int(raw.get("min_steps", ShadowPacingPolicy.min_steps)),
            max_steps=int(raw.get("max_steps", ShadowPacingPolicy.max_steps)),
            max_watermark_span_ms=int(
                raw.get("max_watermark_span_ms", ShadowPacingPolicy.max_watermark_span_ms)
            ),
            max_burn_quarantine_rate=float(
                raw.get("max_burn_quarantine_rate", ShadowPacingPolicy.max_burn_quarantine_rate)
            ),
            max_pinhole_rate=float(raw.get("max_pinhole_rate", ShadowPacingPolicy.max_pinhole_rate)),
            max_target_offset_ma=float(
                raw.get("max_target_offset_ma", ShadowPacingPolicy.max_target_offset_ma)
            ),
        )

    def _handle_shadow_start(self, body: bytes | dict[str, Any] | None) -> tuple[int, dict[str, Any]]:
        payload, err = self._parse_json_body(body)
        if err is not None or payload is None:
            return HTTPStatus.BAD_REQUEST.value, {"error": err or "invalid_body"}
        trial_id = payload.get("trial_id")
        if not trial_id or not isinstance(trial_id, str):
            return HTTPStatus.BAD_REQUEST.value, {"error": "trial_id_required"}
        try:
            pacing = self._pacing_policy(payload)
            baseline = payload.get("baseline_version")
            snapshot = self._workflow.start_shadow_trial(
                trial_id=trial_id, candidate_version=int(payload["candidate_version"]),
                pacing=pacing, baseline_version=None if baseline is None else int(baseline),
            )
            return HTTPStatus.OK.value, snapshot.to_dict()
        except ShadowTrialConflictError as exc:
            return HTTPStatus.CONFLICT.value, {"error": "shadow_conflict", "detail": str(exc)}
        except RuleVersionNotFoundError as exc:
            return HTTPStatus.NOT_FOUND.value, {"error": "rule_not_found", "detail": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_payload", "detail": str(exc)}

    def _handle_shadow_replay(self, body: bytes | dict[str, Any] | None) -> tuple[int, dict[str, Any]]:
        payload, err = self._parse_json_body(body)
        if err is not None or payload is None:
            return HTTPStatus.BAD_REQUEST.value, {"error": err or "invalid_body"}
        trial_id = payload.get("trial_id")
        raw_samples = payload.get("samples")
        if not trial_id or not isinstance(trial_id, str) or not isinstance(raw_samples, list):
            return HTTPStatus.BAD_REQUEST.value, {"error": "trial_id_and_samples_required"}
        try:
            samples = [JigCurrentSample.from_dict(item) for item in raw_samples]
            outcome = self._workflow.replay_shadow_batch(
                trial_id=trial_id, samples=samples,
                watermark_ms=int(payload.get("watermark_ms", 1_700_000_100_000)),
                commit_key=None if payload.get("commit_key") is None else str(payload["commit_key"]),
            )
            verdict = self._workflow.get_shadow_verdict(trial_id)
            return HTTPStatus.OK.value, {"replay": outcome.to_dict(), "verdict": verdict.to_dict()}
        except ShadowTrialConflictError as exc:
            return HTTPStatus.CONFLICT.value, {"error": "shadow_conflict", "detail": str(exc)}
        except CommitConflictError as exc:
            return HTTPStatus.CONFLICT.value, {"error": "conflict", "detail": str(exc)}
        except RuleVersionNotFoundError as exc:
            return HTTPStatus.NOT_FOUND.value, {"error": "rule_not_found", "detail": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_payload", "detail": str(exc)}

    def _handle_shadow_verdict(self, query: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        trial_id = (query.get("trial_id") or [""])[0]
        if not trial_id:
            return HTTPStatus.BAD_REQUEST.value, {"error": "trial_id_required"}
        try:
            return HTTPStatus.OK.value, self._workflow.get_shadow_verdict(trial_id).to_dict()
        except ShadowTrialConflictError as exc:
            return HTTPStatus.NOT_FOUND.value, {"error": "trial_not_found", "detail": str(exc)}

    def _handle_shadow_evidence(self, query: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        trial_id = (query.get("trial_id") or [""])[0]
        if not trial_id:
            return HTTPStatus.BAD_REQUEST.value, {"error": "trial_id_required"}
        try:
            snapshot = self._workflow.get_shadow_snapshot(trial_id)
            return HTTPStatus.OK.value, {
                **snapshot.to_dict(),
                "evidence_digest": self._workflow.shadow_evidence_digest(trial_id),
            }
        except ShadowTrialConflictError as exc:
            return HTTPStatus.NOT_FOUND.value, {"error": "trial_not_found", "detail": str(exc)}

    def _handle_shadow_promote(self, body: bytes | dict[str, Any] | None) -> tuple[int, dict[str, Any]]:
        payload, err = self._parse_json_body(body)
        if err is not None or payload is None:
            return HTTPStatus.BAD_REQUEST.value, {"error": err or "invalid_body"}
        trial_id = payload.get("trial_id")
        if not trial_id or not isinstance(trial_id, str):
            return HTTPStatus.BAD_REQUEST.value, {"error": "trial_id_required"}
        action = str(payload.get("action", "promote"))
        try:
            if action == "abort":
                snapshot = self._workflow.abort_shadow_trial(
                    trial_id, reason=str(payload.get("reason", "manual_abort"))
                )
                return HTTPStatus.OK.value, snapshot.to_dict()
            result = self._workflow.promote_shadow_trial(
                trial_id, force=bool(payload.get("force", False))
            )
            return HTTPStatus.OK.value, result
        except ShadowTrialConflictError as exc:
            return HTTPStatus.CONFLICT.value, {"error": "shadow_conflict", "detail": str(exc)}
        except RuleVersionNotFoundError as exc:
            return HTTPStatus.NOT_FOUND.value, {"error": "rule_not_found", "detail": str(exc)}

    def _handle_post_retract(self, body: bytes | dict[str, Any] | None) -> tuple[int, dict[str, Any]]:
        payload, err = self._parse_json_body(body)
        if err is not None or payload is None:
            return HTTPStatus.BAD_REQUEST.value, {"error": err or "invalid_body"}
        commit_key = payload.get("commit_key")
        if not commit_key or not isinstance(commit_key, str):
            return HTTPStatus.BAD_REQUEST.value, {"error": "commit_key_required"}
        try:
            return HTTPStatus.OK.value, self._workflow.retract_commit(commit_key)
        except CommitNotFoundError as exc:
            return HTTPStatus.NOT_FOUND.value, {"error": "commit_not_found", "detail": str(exc)}


def create_http_server(host: str, port: int, workflow: PlatingAlignmentWorkflow) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to a PlatingHttpRouter."""
    router = PlatingHttpRouter(workflow)

    class _PlatingRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            self._send_json(*router.dispatch("GET", self.path))

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            self._send_json(*router.dispatch("POST", self.path, raw))

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

    return ThreadingHTTPServer((host, port), _PlatingRequestHandler)
