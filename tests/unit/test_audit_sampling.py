"""Audit-log sampling (ETDI design v0.323, §9 OQ#113 option (e), user decision; AC-ETDI-1.0.481, tasks .1954–.1961).

Every call writes a summary entry (hashed input plus a key-only summary, as before). A call also writes its full entry
— the arguments with secret-looking values redacted, plus the result body — when it errored or came back empty, when an
Admin caller sets the trace-this-call flag (the ``X-Audit-Trace`` request header), or at the configured random sample
rate (0.0 by default). Monitoring traffic (/health, /metrics) writes no entry, and an empty result is its own outcome.

Every test writes under tmp_path; none touches the live logs/audit.jsonl.
"""

import json

import pytest

_SETTING_ENV = ("MCP_GATEWAY_AUDIT_FULL_SAMPLE_RATE", "MCP_GATEWAY_AUDIT_FULL_ON_ERROR_OR_EMPTY",
                "MCP_GATEWAY_AUDIT_TRACE_ON_REQUEST")


# ── .1954: the settings and their defaults ──────────────────────────────


def test_audit_sampling_settings_default_to_the_decided_values(monkeypatch):
    from src.core.config import Settings

    for name in _SETTING_ENV:
        monkeypatch.delenv(name, raising=False)
    s = Settings()
    assert s.AUDIT_FULL_SAMPLE_RATE == 0.0
    assert s.AUDIT_FULL_ON_ERROR_OR_EMPTY is True
    assert s.AUDIT_TRACE_ON_REQUEST is True


def test_audit_sampling_settings_read_the_gateway_env_prefix(monkeypatch):
    from src.core.config import Settings

    monkeypatch.setenv("MCP_GATEWAY_AUDIT_FULL_SAMPLE_RATE", "0.25")
    monkeypatch.setenv("MCP_GATEWAY_AUDIT_FULL_ON_ERROR_OR_EMPTY", "false")
    monkeypatch.setenv("MCP_GATEWAY_AUDIT_TRACE_ON_REQUEST", "false")
    s = Settings()
    assert s.AUDIT_FULL_SAMPLE_RATE == 0.25
    assert s.AUDIT_FULL_ON_ERROR_OR_EMPTY is False
    assert s.AUDIT_TRACE_ON_REQUEST is False


# ── shared: a small app behind AuditMiddleware, and the MCP outcome writer ──


def _middleware_app(log_path):
    """Routes shaped like the REST tools route: it reports the backend's status, result and arguments on request.state."""
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from src.security.audit import AuditMiddleware

    def tool(body, status=200):
        async def endpoint(request):
            request.state.audit_status_code = status
            request.state.audit_input = {"query": "REST vs gRPC", "api_key": "sk-test-not-real"}
            request.state.audit_result = body
            return JSONResponse({"body": body}, status_code=status)
        return endpoint

    async def plain(request):
        return JSONResponse({"ok": True})

    app = Starlette(routes=[
        Route("/v1/tools/ok", tool({"results": [{"id": "ch-1", "score": 0.91}]}), methods=["POST"]),
        Route("/v1/tools/empty", tool({"results": []}), methods=["POST"]),
        Route("/v1/tools/fail", tool({"error": "upstream said no"}, status=503), methods=["POST"]),
        Route("/health", plain), Route("/metrics", plain), Route("/metrics/", plain),
    ])
    return AuditMiddleware(app, log_path=str(log_path))


def _entries(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _post(log_path, route, headers=None):
    from starlette.testclient import TestClient

    TestClient(_middleware_app(log_path)).post(route, headers=headers or {})
    [entry] = _entries(log_path)
    return entry


@pytest.fixture
def audit_settings(monkeypatch):
    """The live settings object at the decided defaults; a test changes one value at a time."""
    from src.core.config import settings

    monkeypatch.setattr(settings, "AUDIT_FULL_SAMPLE_RATE", 0.0)
    monkeypatch.setattr(settings, "AUDIT_FULL_ON_ERROR_OR_EMPTY", True)
    monkeypatch.setattr(settings, "AUDIT_TRACE_ON_REQUEST", True)
    return settings


def _mcp_request(monkeypatch, headers=()):
    """FastMCP's current HTTP request for an MCP tool call: its POST /mcp/messages/."""
    import fastmcp.server.dependencies
    from starlette.requests import Request

    request = Request({"type": "http", "method": "POST", "path": "/mcp/messages/", "query_string": b"session_id=s1",
                       "headers": [(k.encode(), v.encode()) for k, v in headers], "client": ("10.0.0.7", 5555),
                       "state": {}})
    monkeypatch.setattr(fastmcp.server.dependencies, "get_http_request", lambda: request)


def _mcp_outcome(tmp_path, result=None, coarse=None):
    """Write one MCP tool call's outcome entry, as the FastMCP middleware does, and return it."""
    from src.security import tool_errors

    tool_errors._audit_outcome("hybrid_search", {"query": "REST vs gRPC", "token": "t-test-not-real"}, coarse,
                               ("s1", "7"), result=result)
    [entry] = _entries(tmp_path / "audit_errors.jsonl")
    return entry


class _ToolResult:
    """The shape of FastMCP's ToolResult that the outcome writer reads."""

    def __init__(self, structured):
        self.structured_content = structured
        self.content = []
        self.is_error = False


# ── .1956: when a call writes its full entry ────────────────────────────


def test_a_plain_success_writes_only_its_summary(tmp_path, audit_settings):
    entry = _post(tmp_path / "a.jsonl", "/v1/tools/ok")
    assert entry["full"] is False
    assert "result" not in entry and "input" not in entry and "full_reason" not in entry
    assert len(entry["input_hash"]) == 64 and entry["input_summary"].startswith("keys=")


def test_an_errored_call_writes_its_full_entry(tmp_path, audit_settings):
    entry = _post(tmp_path / "a.jsonl", "/v1/tools/fail")
    assert entry["status"] == "error"
    assert entry["full"] is True and entry["full_reason"] == "error"
    assert entry["result"] == {"error": "upstream said no"}


def test_an_empty_call_writes_its_full_entry(tmp_path, audit_settings):
    entry = _post(tmp_path / "a.jsonl", "/v1/tools/empty")
    assert entry["full"] is True and entry["full_reason"] == "empty"
    assert entry["result"] == {"results": []}


def test_the_full_entry_carries_the_arguments_with_secret_values_redacted(tmp_path, audit_settings):
    entry = _post(tmp_path / "a.jsonl", "/v1/tools/fail")
    assert entry["input"] == {"query": "REST vs gRPC", "api_key": "[REDACTED]"}
    assert "sk-test-not-real" not in json.dumps(entry)


def test_errors_and_empties_write_only_a_summary_when_that_rule_is_off(tmp_path, audit_settings):
    audit_settings.AUDIT_FULL_ON_ERROR_OR_EMPTY = False
    assert _post(tmp_path / "a.jsonl", "/v1/tools/fail")["full"] is False
    assert _post(tmp_path / "b.jsonl", "/v1/tools/empty")["full"] is False


def test_an_admin_trace_flag_writes_the_full_entry_of_a_plain_success(tmp_path, audit_settings):
    entry = _post(tmp_path / "a.jsonl", "/v1/tools/ok", headers={"X-Audit-Trace": "true"})
    assert entry["full"] is True and entry["full_reason"] == "trace"
    assert entry["result"] == {"results": [{"id": "ch-1", "score": 0.91}]}


def test_the_trace_flag_is_ignored_when_trace_on_request_is_off(tmp_path, audit_settings):
    audit_settings.AUDIT_TRACE_ON_REQUEST = False
    assert _post(tmp_path / "a.jsonl", "/v1/tools/ok", headers={"X-Audit-Trace": "true"})["full"] is False


def test_a_trace_flag_that_is_not_true_is_no_flag(tmp_path, audit_settings):
    assert _post(tmp_path / "a.jsonl", "/v1/tools/ok", headers={"X-Audit-Trace": "no"})["full"] is False


def test_sample_rate_one_writes_every_calls_full_entry(tmp_path, audit_settings):
    audit_settings.AUDIT_FULL_SAMPLE_RATE = 1.0
    entry = _post(tmp_path / "a.jsonl", "/v1/tools/ok")
    assert entry["full"] is True and entry["full_reason"] == "sample"


def test_an_mcp_plain_success_writes_only_its_summary(tmp_path, audit_settings, monkeypatch):
    _mcp_request(monkeypatch)
    entry = _mcp_outcome(tmp_path, result=_ToolResult({"results": [{"id": "ch-1"}]}))
    assert entry["status"] == "success" and entry["full"] is False and "result" not in entry


def test_an_mcp_errored_call_writes_its_full_entry(tmp_path, audit_settings, monkeypatch):
    _mcp_request(monkeypatch)
    entry = _mcp_outcome(tmp_path, coarse="unavailable")
    assert entry["full"] is True and entry["full_reason"] == "error"
    assert entry["input"] == {"query": "REST vs gRPC", "token": "[REDACTED]"}


def test_an_mcp_empty_call_writes_its_full_entry(tmp_path, audit_settings, monkeypatch):
    _mcp_request(monkeypatch)
    entry = _mcp_outcome(tmp_path, result=_ToolResult({"results": []}))
    assert entry["full"] is True and entry["full_reason"] == "empty" and entry["result"] == {"results": []}


def test_an_mcp_trace_flag_writes_the_full_entry(tmp_path, audit_settings, monkeypatch):
    _mcp_request(monkeypatch, headers=[("x-audit-trace", "1")])
    entry = _mcp_outcome(tmp_path, result=_ToolResult({"results": [{"id": "ch-1"}]}))
    assert entry["full"] is True and entry["full_reason"] == "trace"


def test_mcp_sample_rate_one_writes_every_calls_full_entry(tmp_path, audit_settings, monkeypatch):
    audit_settings.AUDIT_FULL_SAMPLE_RATE = 1.0
    _mcp_request(monkeypatch)
    entry = _mcp_outcome(tmp_path, result=_ToolResult({"results": [{"id": "ch-1"}]}))
    assert entry["full"] is True and entry["full_reason"] == "sample"


def test_the_fastmcp_middleware_hands_the_tool_result_to_the_outcome_entry(tmp_path, audit_settings, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from src.security import tool_errors

    _mcp_request(monkeypatch)
    context = SimpleNamespace(message=SimpleNamespace(name="hybrid_search", arguments={"query": "REST vs gRPC"}),
                              fastmcp_context=SimpleNamespace(request_id="7"))

    async def call_next(_context):
        return _ToolResult({"results": []})

    asyncio.run(tool_errors.validation_error_middleware().on_call_tool(context, call_next))
    [entry] = _entries(tmp_path / "audit_errors.jsonl")
    assert entry["full"] is True and entry["full_reason"] == "empty" and entry["result"] == {"results": []}


def _rest_route_entry(tmp_path, tool, body, status_code=200, payload=None, headers=None):
    """One call through the real REST tools route (src.tools_rest_api) behind AuditMiddleware, the backend mocked."""
    from unittest.mock import AsyncMock, MagicMock

    from fastapi import FastAPI
    from starlette.testclient import TestClient

    from src.core.config import Settings
    from src.security.audit import AuditMiddleware
    from src.tool_dispatcher import ToolDispatcher
    from src.tools_rest_api import create_tools_router

    dispatcher = ToolDispatcher(Settings())
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(body=body, status_code=status_code, elapsed_ms=1.0))
    if tool is None:   # a dispatched (non-handler) tool
        from src.security.tool_errors import HANDLER_TOOLS

        tool = next(n for n in sorted(dispatcher.routes) if n not in HANDLER_TOOLS and n not in
                    {"convert_pdf", "convert_pdf_to_json", "batch_extract_metadata", "batch_enrich_metadata"})
    log_path = tmp_path / "rest.jsonl"
    app = FastAPI()
    app.include_router(create_tools_router(dispatcher))
    app.add_middleware(AuditMiddleware, log_path=str(log_path))
    TestClient(app).post(f"/api/v1/tools/{tool}", json=payload or {}, headers=headers or {})
    [entry] = _entries(log_path)
    return entry


def test_the_rest_routes_handler_tool_hands_its_arguments_and_result_to_the_full_entry(tmp_path, audit_settings):
    empty = {"results": [], "execution_status": "complete", "retrieval_outcome": "no_results"}  # AC-ETDI-1.0.495 (v0.366): USS-RS's search bodies carry the two status words
    entry = _rest_route_entry(tmp_path, "hybrid_search", empty, payload={"query": "REST vs gRPC"})
    assert entry["full"] is True and entry["full_reason"] == "empty"
    assert entry["input"]["query"] == "REST vs gRPC" and entry["result"] == empty


def test_the_rest_routes_dispatched_tool_hands_its_result_to_the_full_entry(tmp_path, audit_settings):
    # ETDI-1.0.2424 (AC-ETDI-1.0.555, v0.505): the raw REST path runs the tool's model first; a2a_cancel_task without
    # task_id is refused 400 invalid_request before dispatch, and the full entry still carries the redacted arguments
    entry = _rest_route_entry(tmp_path, None, {"error": "backend returned HTTP 422"}, status_code=422,
                              payload={"password": "p-test-not-real"})
    assert entry["full"] is True and entry["full_reason"] == "error" and entry["status_code"] == 400
    assert entry["result"] == {"error": "invalid_request"} and entry["input"] == {"password": "[REDACTED]"}


def test_the_rest_routes_dispatched_tool_hands_a_backend_error_to_the_full_entry(tmp_path, audit_settings):
    entry = _rest_route_entry(tmp_path, None, {"error": "backend returned HTTP 422"}, status_code=422,
                              payload={"task_id": "t-1"})   # .2430: an undeclared key is refused 400
    assert entry["full"] is True and entry["full_reason"] == "error" and entry["status_code"] == 422
    assert entry["result"] == {"error": "backend returned HTTP 422"} and entry["input"] == {"task_id": "t-1"}


# ── .1958: monitoring traffic writes no entry ───────────────────────────
# 50,109 of the live log's 50,850 entries (98.6%) were /metrics scrapes on 2026-11-30.


@pytest.mark.parametrize("path", ["/health", "/metrics", "/metrics/"])
def test_monitoring_requests_write_no_audit_entry(tmp_path, audit_settings, path):
    from starlette.testclient import TestClient

    log_path = tmp_path / "a.jsonl"
    assert TestClient(_middleware_app(log_path)).get(path).status_code == 200
    assert _entries(log_path) == []


# ── .1960: an empty result is its own outcome ───────────────────────────


def test_an_empty_rest_call_logs_outcome_empty(tmp_path, audit_settings):
    entry = _post(tmp_path / "a.jsonl", "/v1/tools/empty")
    assert (entry["status"], entry["status_code"]) == ("empty", 200)


def test_an_empty_call_logs_outcome_empty_even_when_it_writes_only_a_summary(tmp_path, audit_settings):
    audit_settings.AUDIT_FULL_ON_ERROR_OR_EMPTY = False
    entry = _post(tmp_path / "a.jsonl", "/v1/tools/empty")
    assert entry["status"] == "empty" and entry["full"] is False


def test_an_empty_mcp_call_logs_outcome_empty(tmp_path, audit_settings, monkeypatch):
    _mcp_request(monkeypatch)
    entry = _mcp_outcome(tmp_path, result=_ToolResult({"nodes": [], "returned": 0, "total_reached": 0}))
    assert (entry["status"], entry["status_code"]) == ("empty", 200)


def test_an_empty_call_through_the_real_rest_route_logs_outcome_empty(tmp_path, audit_settings):
    entry = _rest_route_entry(tmp_path, "hybrid_search", {"results": [], "execution_status": "complete", "retrieval_outcome": "no_results"},
                              payload={"query": "REST vs gRPC"})
    assert entry["status"] == "empty"


# Each USS-RS response shape the 15 handler tools pass through (uss-core / uss-server response structs).
@pytest.mark.parametrize("body, empty", [
    ({"results": [], "token_usage": None}, True),                               # hybrid / semantic / knowledge / ask
    ({"results": [], "total": 0, "query": "q"}, True),                          # scientific, foundation
    ({"items": [], "token_warning": None}, True),                               # hydrate
    ({"start_node_id": "n", "nodes": [], "returned": 0, "total_reached": 0}, True),  # graph traverse
    ({"hits": []}, True),                                                       # diagram search
    ({"ring_0": None, "rings": {}}, True),                                      # ring search, nothing at all
    ({"ring_0": None, "rings": {"1": [], "2": []}}, True),                      # ring search, every ring empty
    ({"results": [{"id": "ch-1"}]}, False),
    ({"ring_0": {"id": "ch-1"}, "rings": {}}, False),                           # an exact hit and no neighbours
    ({"ring_0": None, "rings": {"1": [{"id": "ch-2"}]}}, False),
    ({"nodes": [{"id": "n2"}], "returned": 1, "total_reached": 1}, False),
    ({"status": "ok"}, False),                                                  # no result collection: not "empty"
    ({}, False),
    ([], False),
    (None, False),
])
def test_empty_is_a_known_result_collection_with_nothing_in_it(body, empty):
    from src.security.audit import is_empty_result

    assert is_empty_result(body) is empty


# ── .1958 widened: every health and readiness probe writes no entry ─────
# The user's OQ#113 decision: "/metrics and health checks out of the audit log". The gateway serves /health; the
# platform's probe paths /health/ready and /health/live (src/main.py's metrics exclusions) are excluded too.


@pytest.mark.parametrize("path", ["/health/", "/health/ready", "/health/live", "/health/ready/", "/health/live/"])
def test_health_and_readiness_probes_write_no_audit_entry(tmp_path, audit_settings, path):
    from starlette.testclient import TestClient

    log_path = tmp_path / "a.jsonl"
    TestClient(_middleware_app(log_path)).get(path)
    assert _entries(log_path) == []


def test_a_path_that_only_starts_with_the_word_health_is_still_audited(tmp_path, audit_settings):
    from starlette.testclient import TestClient

    log_path = tmp_path / "a.jsonl"
    TestClient(_middleware_app(log_path)).get("/healthy-looking-route")
    assert [e["tool"] for e in _entries(log_path)] == ["/healthy-looking-route"]


def _served_paths(routes, prefix=""):
    for route in routes:
        path = prefix + getattr(route, "path", "")
        if hasattr(route, "original_router"):   # FastAPI's included router
            yield from _served_paths(route.original_router.routes, prefix)
        else:
            yield path


def test_every_health_or_readiness_route_the_real_app_serves_writes_no_audit_entry(monkeypatch):
    import re

    import src.main
    from src.security.audit import is_excluded_path

    probes = [p for p in _served_paths(src.main.app.routes) if re.search(r"health|ready|live", p, re.IGNORECASE)]
    assert "/health" in probes, probes
    assert [p for p in probes + ["/health/ready", "/health/live"] if not is_excluded_path(p)] == []
