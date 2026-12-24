"""Audit logging tests — WBS-MCP7 (RED).

Covers AC-7.1 (all fields), AC-7.2 (JSONL format), AC-7.3 (no secrets),
AC-7.5 (security events), AC-7.6 (request_id), AC-7.7 (audit-service forwarding),
AC-7.8 (source_ip, actor_sub, tokens_consumed, parent_request_id, agent_depth, security_flags).
"""

import hashlib
import json
from dataclasses import asdict
from unittest.mock import AsyncMock, patch

import pytest

from src.security.audit import (
    AuditMiddleware,
    AuditServiceForwarder,
    SecuritySeverity,
    create_audit_entry,
    hash_input,
    log_security_event,
)

# ── AC-7.1: AuditEntry contains all required fields ─────────────────────


class TestAuditEntryFields:
    """AuditEntry has all 15+ required fields."""

    def test_all_who_fields_present(self) -> None:
        entry = create_audit_entry(
            tenant_id="t1",
            actor_sub="user@example.com",
            tier="gold",
            source_ip="10.0.0.1",
            tool="semantic_search",
            input_data={"query": "test"},
            status="success",
            status_code=200,
            latency_ms=42.0,
            request_id="req-123",
        )
        assert entry.tenant_id == "t1"
        assert entry.actor_sub == "user@example.com"
        assert entry.tier == "gold"
        assert entry.source_ip == "10.0.0.1"

    def test_all_what_fields_present(self) -> None:
        entry = create_audit_entry(
            tenant_id="t1",
            actor_sub="u1",
            tier="free",
            source_ip="1.2.3.4",
            tool="graph_query",
            input_data={"cypher": "MATCH (n) RETURN n"},
            status="success",
            status_code=200,
            latency_ms=10.0,
            request_id="req-456",
        )
        assert entry.tool == "graph_query"
        assert entry.input_hash  # non-empty SHA-256
        assert len(entry.input_hash) == 64  # hex SHA-256
        assert entry.input_summary  # truncated summary

    def test_all_when_fields_present(self) -> None:
        entry = create_audit_entry(
            tenant_id="t1",
            actor_sub="u1",
            tier="free",
            source_ip="1.2.3.4",
            tool="llm_complete",
            input_data={"prompt": "hello"},
            status="success",
            status_code=200,
            latency_ms=150.5,
            request_id="req-789",
        )
        assert entry.timestamp  # ISO 8601
        assert "T" in entry.timestamp  # ISO 8601 format
        assert entry.latency_ms == 150.5

    def test_all_outcome_fields_present(self) -> None:
        entry = create_audit_entry(
            tenant_id="t1",
            actor_sub="u1",
            tier="free",
            source_ip="1.2.3.4",
            tool="code_analyze",
            input_data={"code": "x=1"},
            status="error",
            status_code=500,
            latency_ms=5.0,
            request_id="req-000",
            error_code="INTERNAL_ERROR",
            tokens_consumed=42,
        )
        assert entry.status == "error"
        assert entry.status_code == 500
        assert entry.error_code == "INTERNAL_ERROR"
        assert entry.tokens_consumed == 42

    def test_all_provenance_fields_present(self) -> None:
        entry = create_audit_entry(
            tenant_id="t1",
            actor_sub="u1",
            tier="free",
            source_ip="1.2.3.4",
            tool="a2a_send_message",
            input_data={"content": "arch"},
            status="success",
            status_code=200,
            latency_ms=1000.0,
            request_id="req-parent",
            parent_request_id="req-grandparent",
            agent_depth=2,
        )
        assert entry.request_id == "req-parent"
        assert entry.parent_request_id == "req-grandparent"
        assert entry.agent_depth == 2

    def test_security_flags_field(self) -> None:
        entry = create_audit_entry(
            tenant_id="t1",
            actor_sub="u1",
            tier="free",
            source_ip="1.2.3.4",
            tool="graph_query",
            input_data={"cypher": "DROP TABLE"},
            status="denied",
            status_code=403,
            latency_ms=1.0,
            request_id="req-sec",
            security_flags=["injection_pattern_detected"],
        )
        assert entry.security_flags == ["injection_pattern_detected"]

    def test_defaults_for_optional_fields(self) -> None:
        entry = create_audit_entry(
            tenant_id="t1",
            actor_sub="u1",
            tier="free",
            source_ip="1.2.3.4",
            tool="semantic_search",
            input_data={"query": "x"},
            status="success",
            status_code=200,
            latency_ms=5.0,
            request_id="req-def",
        )
        assert entry.error_code is None
        assert entry.parent_request_id is None
        assert entry.agent_depth == 0
        assert entry.tokens_consumed == 0
        assert entry.security_flags == []


# ── AC-7.2: JSONL format ─────────────────────────────────────────────────


class TestAuditJSONL:
    """Audit entries serialize to valid JSONL."""

    def test_to_json_returns_valid_json(self) -> None:
        entry = create_audit_entry(
            tenant_id="t1",
            actor_sub="u1",
            tier="free",
            source_ip="1.2.3.4",
            tool="semantic_search",
            input_data={"query": "hello"},
            status="success",
            status_code=200,
            latency_ms=10.0,
            request_id="req-json",
        )
        line = entry.to_json()
        parsed = json.loads(line)
        assert parsed["tool"] == "semantic_search"

    def test_to_json_single_line(self) -> None:
        entry = create_audit_entry(
            tenant_id="t1",
            actor_sub="u1",
            tier="free",
            source_ip="1.2.3.4",
            tool="llm_complete",
            input_data={"prompt": "multi\nline"},
            status="success",
            status_code=200,
            latency_ms=5.0,
            request_id="req-sl",
        )
        line = entry.to_json()
        assert "\n" not in line

    def test_asdict_roundtrip(self) -> None:
        entry = create_audit_entry(
            tenant_id="t1",
            actor_sub="u1",
            tier="free",
            source_ip="1.2.3.4",
            tool="hybrid_search",
            input_data={"query": "test"},
            status="success",
            status_code=200,
            latency_ms=8.0,
            request_id="req-rt",
        )
        d = asdict(entry)
        assert isinstance(d, dict)
        assert d["tool"] == "hybrid_search"


# ── AC-7.3: No secrets in audit ──────────────────────────────────────────


class TestNoSecrets:
    """Audit entries never contain raw secrets."""

    def test_input_hashed_not_raw(self) -> None:
        secret_input = {"api_key": "sk-super-secret-key-12345"}
        entry = create_audit_entry(
            tenant_id="t1",
            actor_sub="u1",
            tier="free",
            source_ip="1.2.3.4",
            tool="llm_complete",
            input_data=secret_input,
            status="success",
            status_code=200,
            latency_ms=5.0,
            request_id="req-sec",
        )
        line = entry.to_json()
        assert "sk-super-secret-key-12345" not in line
        assert entry.input_hash == hashlib.sha256(json.dumps(secret_input, sort_keys=True).encode()).hexdigest()

    def test_jwt_not_in_json(self) -> None:
        entry = create_audit_entry(
            tenant_id="t1",
            actor_sub="u1",
            tier="free",
            source_ip="1.2.3.4",
            tool="semantic_search",
            input_data={"token": "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig"},
            status="success",
            status_code=200,
            latency_ms=5.0,
            request_id="req-jwt",
        )
        line = entry.to_json()
        assert "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9" not in line

    def test_input_summary_truncated(self) -> None:
        long_input = {"prompt": "x" * 10000}
        entry = create_audit_entry(
            tenant_id="t1",
            actor_sub="u1",
            tier="free",
            source_ip="1.2.3.4",
            tool="llm_complete",
            input_data=long_input,
            status="success",
            status_code=200,
            latency_ms=5.0,
            request_id="req-trunc",
        )
        assert len(entry.input_summary) <= 200

    def test_input_summary_truncated_many_keys(self) -> None:
        """Summary truncates when there are many keys."""
        big_input = {f"key_{i:04d}": "v" for i in range(100)}
        entry = create_audit_entry(
            tenant_id="t1",
            actor_sub="u1",
            tier="free",
            source_ip="1.2.3.4",
            tool="llm_complete",
            input_data=big_input,
            status="success",
            status_code=200,
            latency_ms=5.0,
            request_id="req-trunc2",
        )
        assert len(entry.input_summary) <= 200


# ── AC-7.3 (continued): hash_input utility ────────────────────────────


class TestHashInput:
    """SHA-256 hashing of input data."""

    def test_deterministic_hash(self) -> None:
        data = {"query": "hello world"}
        assert hash_input(data) == hash_input(data)

    def test_different_inputs_different_hashes(self) -> None:
        assert hash_input({"a": 1}) != hash_input({"a": 2})

    def test_returns_hex_sha256(self) -> None:
        h = hash_input({"x": "y"})
        assert len(h) == 64
        int(h, 16)  # valid hex


# ── AC-7.5: Security events with severity ───────────────────────────────


class TestSecurityEvents:
    """Security events logged with severity levels."""

    def test_severity_enum_values(self) -> None:
        assert SecuritySeverity.LOW.value == "low"
        assert SecuritySeverity.MEDIUM.value == "medium"
        assert SecuritySeverity.HIGH.value == "high"
        assert SecuritySeverity.CRITICAL.value == "critical"

    def test_log_security_event_emits_warning(self, caplog) -> None:
        import logging

        with caplog.at_level(logging.WARNING, logger="mcp_gateway.security"):
            log_security_event(
                event_type="cypher_injection",
                severity=SecuritySeverity.HIGH,
                detail="CREATE keyword blocked",
                request_id="req-001",
            )
        assert any("SECURITY_EVENT" in r.message for r in caplog.records)
        assert any("cypher_injection" in r.message for r in caplog.records)
        assert any("high" in r.message for r in caplog.records)

    def test_log_security_event_critical_uses_error_level(self, caplog) -> None:
        import logging

        with caplog.at_level(logging.ERROR, logger="mcp_gateway.security"):
            log_security_event(
                event_type="brute_force",
                severity=SecuritySeverity.CRITICAL,
                detail="multiple auth failures",
                request_id="req-002",
            )
        assert any(r.levelno >= logging.ERROR for r in caplog.records)


# ── AC-7.7: AuditServiceForwarder ──────────────────────────────────────


class TestAuditServiceForwarder:
    """Forwarding audit entries to audit-service :8084."""

    @pytest.mark.asyncio
    async def test_forwards_entry_via_http_post(self) -> None:
        forwarder = AuditServiceForwarder(audit_service_url="http://localhost:8084")
        entry = create_audit_entry(
            tenant_id="t1",
            actor_sub="u1",
            tier="free",
            source_ip="1.2.3.4",
            tool="semantic_search",
            input_data={"query": "test"},
            status="success",
            status_code=200,
            latency_ms=10.0,
            request_id="req-fwd",
        )
        with patch("src.security.audit.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=AsyncMock(status_code=201))
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_cls.return_value = mock_client
            await forwarder.forward(entry)
            mock_client.post.assert_called_once()

    @pytest.mark.asyncio
    async def test_graceful_fallback_on_connection_error(self, tmp_path) -> None:
        forwarder = AuditServiceForwarder(
            audit_service_url="http://localhost:8084",
            fallback_path=str(tmp_path / "fallback.jsonl"),
        )
        entry = create_audit_entry(
            tenant_id="t1",
            actor_sub="u1",
            tier="free",
            source_ip="1.2.3.4",
            tool="graph_query",
            input_data={"cypher": "MATCH (n) RETURN n"},
            status="success",
            status_code=200,
            latency_ms=5.0,
            request_id="req-fb",
        )
        with patch("src.security.audit.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(side_effect=ConnectionError("no audit svc"))
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_cls.return_value = mock_client
            await forwarder.forward(entry)  # should not raise
        # Verify fallback JSONL was written
        fallback_file = tmp_path / "fallback.jsonl"
        assert fallback_file.exists()
        line = fallback_file.read_text().strip()
        parsed = json.loads(line)
        assert parsed["tool"] == "graph_query"


# ── AC-7.2: AuditMiddleware writes JSONL ───────────────────────────────


class TestAuditMiddleware:
    """AuditMiddleware integration behavior."""

    def test_middleware_importable(self) -> None:
        assert AuditMiddleware is not None

    def test_writes_jsonl_on_request(self, tmp_path) -> None:
        from fastapi import FastAPI, Request
        from starlette.testclient import TestClient

        log_path = tmp_path / "audit.jsonl"
        app = FastAPI()
        app.add_middleware(AuditMiddleware, log_path=str(log_path))

        @app.get("/test")
        async def _test(request: Request):
            return {"ok": True}

        client = TestClient(app)
        client.get("/test")
        assert log_path.exists()
        lines = log_path.read_text().strip().split("\n")
        assert len(lines) >= 1
        parsed = json.loads(lines[0])
        assert "timestamp" in parsed
        assert "latency_ms" in parsed

    def test_health_not_audited(self, tmp_path) -> None:
        from fastapi import FastAPI, Request
        from starlette.testclient import TestClient

        log_path = tmp_path / "audit.jsonl"
        app = FastAPI()
        app.add_middleware(AuditMiddleware, log_path=str(log_path))

        @app.get("/health")
        async def _health(request: Request):
            return {"status": "ok"}

        client = TestClient(app)
        client.get("/health")
        # Health should not produce audit entries
        if log_path.exists():
            assert log_path.read_text().strip() == ""


# ── ETDI-1.0.1784 (AC-ETDI-1.0.451, v0.264): the audit outcome is the real result ─────────────────────────────────────
# Measured live 2026-11-29 (notes oq108-validation-errors-2026-11-29): failed MCP tool calls were audited
# `mcp:tools/call:<name>` status "success" 202 — over SSE the POST is answered 202 before the tool runs — and a REST call
# whose backend returned 422 was audited "success" 200 (the REST wrapper answers 200).


class TestAuditOutcomeIsTheRealResult:
    def test_an_mcp_tools_call_post_is_accepted_not_success(self, tmp_path) -> None:
        from starlette.responses import Response
        from starlette.testclient import TestClient

        log_path = tmp_path / "audit.jsonl"

        async def accepted(scope, receive, send):
            await Response(status_code=202)(scope, receive, send)

        client = TestClient(AuditMiddleware(accepted, log_path=str(log_path)))
        client.post("/mcp/messages/?session_id=abc", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                                            "params": {"name": "semantic_search", "arguments": {"query": "x"}}})
        [entry] = [json.loads(line) for line in log_path.read_text().splitlines()]
        assert entry["tool"] == "mcp:tools/call:semantic_search" and entry["status"] == "accepted", entry

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("args", "backend", "code"), [
        ({"query": "fencing tokens", "top_k": 0}, None, "invalid_request"),
        ({"query": "fencing tokens"}, (422, {"error": "backend returned HTTP 422", "detail": "unknown field"}), "invalid_request"),
        # a result with something in it: {"results": []} (4cfafb2's body) logs "empty" since AC-ETDI-1.0.481 (v0.323)
        ({"query": "fencing tokens"}, (200, {"results": [{"id": "ch-1", "score": 0.9}], "execution_status": "complete", "retrieval_outcome": "results"}), None),
    ], ids=["validation", "backend_422", "success"])
    async def test_an_mcp_tool_call_writes_its_real_outcome(self, args, backend, code) -> None:
        from pathlib import Path
        from unittest.mock import AsyncMock, MagicMock

        from fastmcp import Client

        from src.security import external_contract, tool_errors
        from src.security.output_sanitizer import OutputSanitizer
        from src.server import create_mcp_server
        from src.tool_registry import ToolRegistry

        dispatcher = MagicMock()
        if backend:
            dispatcher.dispatch = AsyncMock(return_value=MagicMock(body=backend[1], status_code=backend[0]))
        server = create_mcp_server(ToolRegistry(Path(__file__).parents[3] / "config" / "tools.yaml"), dispatcher, OutputSanitizer())
        async with Client(server) as client:
            await client.call_tool("semantic_search", args, raise_on_error=False)
        log = Path(tool_errors._audit_log_path())
        outcomes = [e for e in map(json.loads, log.read_text().splitlines()) if e["tool"] == "mcp:tools/call:semantic_search"]
        assert len(outcomes) == 1, outcomes
        [o] = outcomes
        assert (o["status"], o["error_code"]) == (("error", code) if code else ("success", None)), o
        assert o["input_hash"], o   # arguments hashed, as on every audit entry

    # ETDI-1.0.2424 (AC-ETDI-1.0.555, v0.505): the raw REST path runs the tool's model first, so an empty body to
    # a2a_cancel_task (task_id required) is refused 400 before dispatch; a valid body still reaches the backend's 422.
    @pytest.mark.parametrize(("body", "status_code"), [({}, 400), ({"task_id": "t-1"}, 422)],
                             ids=["refused-by-its-model", "backend-422"])
    def test_a_rest_call_whose_backend_returned_422_is_audited_as_an_error(self, tmp_path, body, status_code) -> None:
        from unittest.mock import AsyncMock, MagicMock

        from fastapi import FastAPI
        from starlette.testclient import TestClient

        from src.core.config import Settings
        from src.security.tool_errors import HANDLER_TOOLS as EXTERNAL_TOOLS
        from src.tool_dispatcher import ToolDispatcher
        from src.tools_rest_api import create_tools_router

        dispatcher = ToolDispatcher(Settings())
        tool = next(n for n in sorted(dispatcher.routes) if n not in EXTERNAL_TOOLS and n not in
                    {"convert_pdf", "convert_pdf_to_json", "batch_extract_metadata", "batch_enrich_metadata"})
        dispatcher.dispatch = AsyncMock(return_value=MagicMock(body={"error": "backend returned HTTP 422"}, status_code=422,
                                                               elapsed_ms=1.0))
        log_path = tmp_path / "audit.jsonl"
        app = FastAPI()
        app.include_router(create_tools_router(dispatcher))
        app.add_middleware(AuditMiddleware, log_path=str(log_path))
        assert tool == "a2a_cancel_task", tool   # the body above is written for it
        TestClient(app).post(f"/api/v1/tools/{tool}", json=body)
        [entry] = [json.loads(line) for line in log_path.read_text().splitlines()]
        assert (entry["status"], entry["status_code"]) == ("error", status_code), (tool, entry)


# ETDI-1.0.1786 (AC-ETDI-1.0.451 reopened, v0.265): a failed backend call keeps its error_detail entry and its outcome
# entry, and the two share one non-empty request id (all 50,759 live entries had request_id "" — nothing could join them).
@pytest.mark.asyncio
async def test_a_failed_backend_calls_detail_and_outcome_entries_share_one_request_id() -> None:
    from pathlib import Path
    from unittest.mock import AsyncMock, MagicMock

    from fastmcp import Client

    from src.security import external_contract, tool_errors
    from src.security.output_sanitizer import OutputSanitizer
    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(
        body={"error": "backend returned HTTP 422", "detail": "unknown field `min_score`"}, status_code=422))
    server = create_mcp_server(ToolRegistry(Path(__file__).parents[3] / "config" / "tools.yaml"), dispatcher, OutputSanitizer())
    async with Client(server) as client:
        for _ in range(2):
            await client.call_tool("semantic_search", {"query": "fencing tokens"}, raise_on_error=False)
    entries = [json.loads(line) for line in Path(tool_errors._audit_log_path()).read_text().splitlines()]
    details = [e for e in entries if e["tool"] == "semantic_search"]
    outcomes = [e for e in entries if e["tool"] == "mcp:tools/call:semantic_search"]
    assert len(details) == len(outcomes) == 2, entries
    for detail, outcome in zip(details, outcomes):
        assert detail["request_id"] and detail["request_id"] == outcome["request_id"], (detail, outcome)
        assert detail["error_detail"] and outcome["status"] == "error"
    assert details[0]["request_id"] != details[1]["request_id"]


# ETDI-1.0.1786 (AC-ETDI-1.0.451, v0.265; orchestrator 2026-11-29): EVERY audit entry carries a non-empty request id —
# AuditMiddleware's own entries included (they read an x-request-id header nothing sets, so all were "") — and on the
# REST route a failed backend call's middleware, detail and outcome entries join on the HTTP request's id.
class TestEveryAuditEntryHasARequestId:
    def test_an_entry_created_without_an_id_still_gets_one(self) -> None:
        a = create_audit_entry(tenant_id="t", actor_sub="s", tier="x", source_ip="ip", tool="t", input_data={},
                               status="success", status_code=200, latency_ms=0.0)
        b = create_audit_entry(tenant_id="t", actor_sub="s", tier="x", source_ip="ip", tool="t", input_data={},
                               status="success", status_code=200, latency_ms=0.0)
        assert a.request_id and b.request_id and a.request_id != b.request_id

    def test_an_http_request_entry_has_its_own_non_empty_request_id(self, tmp_path) -> None:
        from fastapi import FastAPI
        from starlette.testclient import TestClient

        log_path = tmp_path / "audit.jsonl"
        app = FastAPI()
        app.add_middleware(AuditMiddleware, log_path=str(log_path))

        # an audited path: /metrics/ (7582759's choice) writes no entry since AC-ETDI-1.0.481 (v0.323)
        @app.get("/api/idle-timeout/status")
        async def status():
            return {}

        client = TestClient(app)
        client.get("/api/idle-timeout/status")
        client.get("/api/idle-timeout/status")
        ids = [json.loads(line)["request_id"] for line in log_path.read_text().splitlines()]
        assert len(ids) == 2 and all(ids) and ids[0] != ids[1], ids

    def test_a_failed_rest_call_joins_its_middleware_and_detail_entries_on_one_id(self, tmp_path, monkeypatch) -> None:
        from unittest.mock import AsyncMock, MagicMock

        from fastapi import FastAPI
        from starlette.testclient import TestClient

        from src.core.config import Settings
        from src.security import external_contract, tool_errors
        from src.tool_dispatcher import ToolDispatcher
        from src.tools_rest_api import create_tools_router

        log_path = tmp_path / "audit.jsonl"
        monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(log_path))
        dispatcher = ToolDispatcher(Settings())
        dispatcher.dispatch = AsyncMock(return_value=MagicMock(body={"error": "backend returned HTTP 422", "detail": "x"},
                                                               status_code=422, elapsed_ms=1.0))
        app = FastAPI()
        app.include_router(create_tools_router(dispatcher))
        app.add_middleware(AuditMiddleware, log_path=str(log_path))
        TestClient(app).post("/api/v1/tools/semantic_search", json={"query": "fencing tokens"})
        entries = [json.loads(line) for line in log_path.read_text().splitlines()]
        by_tool = {e["tool"]: e for e in entries}
        middleware, detail = by_tool["/api/v1/tools/semantic_search"], by_tool["semantic_search"]
        assert middleware["request_id"] and middleware["request_id"] == detail["request_id"], entries
        assert middleware["status"] == "error"


# ETDI-1.0.1788 (AC-ETDI-1.0.451 reopened, v0.266): over SSE a tools/call's HTTP "accepted" entry has its own non-empty
# request id (never the call's), and it plus the call's outcome entry both record the MCP session id plus the JSON-RPC
# message id, so the two join on (session, message). Real gateway MCP server over SSE, served by uvicorn (an SSE stream
# never ends under TestClient); both writers point at one tmp file.
def test_an_sse_tools_call_accepted_and_outcome_entries_join_on_session_and_message_id(tmp_path, monkeypatch) -> None:
    import socket
    import threading
    import time
    from pathlib import Path
    from unittest.mock import AsyncMock, MagicMock
    from urllib.parse import parse_qs, urlparse

    import httpx
    import uvicorn
    from fastapi import FastAPI

    from src.security import external_contract, tool_errors
    from src.security.output_sanitizer import OutputSanitizer
    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    log = tmp_path / "audit.jsonl"
    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(log))
    dispatcher = MagicMock()
    # a result with something in it: {"results": []} (446b686's body) logs "empty" since AC-ETDI-1.0.481 (v0.323)
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(body={"results": [{"id": "ch-1", "score": 0.9}],
                                                                 "execution_status": "complete", "retrieval_outcome": "results"},
                                                           status_code=200))
    mcp = create_mcp_server(ToolRegistry(Path(__file__).parents[3] / "config" / "tools.yaml"), dispatcher, OutputSanitizer())
    app = FastAPI()
    app.mount("/mcp", mcp.http_app(transport="sse"))
    app.add_middleware(AuditMiddleware, log_path=str(log))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, lifespan="off", log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        base = f"http://127.0.0.1:{port}"
        with httpx.stream("GET", f"{base}/mcp/sse", timeout=15) as sse:
            lines = sse.iter_lines()
            endpoint = next(line for line in lines if line.startswith("data:"))[len("data: "):]
            session = parse_qs(urlparse(endpoint).query)["session_id"][0]
            post = lambda body: httpx.post(f"{base}{endpoint}", json=body, timeout=10)
            post({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}})
            next(line for line in lines if line.startswith("data:") and '"id":1' in line)
            post({"jsonrpc": "2.0", "method": "notifications/initialized"})
            post({"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                  "params": {"name": "semantic_search", "arguments": {"query": "fencing tokens"}}})
            next(line for line in lines if line.startswith("data:") and '"id":7' in line)
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    calls = [e for e in entries if e["tool"] == "mcp:tools/call:semantic_search"]
    [accepted] = [e for e in calls if e["status"] == "accepted"]
    [outcome] = [e for e in calls if e["status"] == "success"]
    assert accepted["request_id"] and outcome["request_id"] and accepted["request_id"] != outcome["request_id"]
    for e in (accepted, outcome):
        assert (e.get("mcp_session_id"), e.get("jsonrpc_id")) == (session, "7"), e
