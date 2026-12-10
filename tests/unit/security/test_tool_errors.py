"""ETDI-1.0.2332 RED (AC-ETDI-1.0.430 reopened, §9 OQ#103 FOLLOW-UP due since §9 OQ#94 v0.366; design v0.421).

OQ#103 (DECIDED v0.257): "the seven codes stay; FOLLOW-UP: `partial` plus `timeout` codes are added once §9 OQ#94's
contract exists". OQ#94 (DECIDED v0.366): a search that did not complete "is shown to end users as partial, never as an
empty 'no results'" (user: "strip them, and show partial results"); "503 only when none of the searched collections
answers".

Mapping (orchestrator go, v0.421):
- ``timeout``: a backend 504 and the dispatcher's ToolTimeoutError, in the SHARED vocabulary (tool_errors), so the live
  Admin path and the dormant external contract map a timeout the same way — OQ#103 is one code list; 502 and 503 stay
  ``unavailable``;
- ``partial`` is a status, never an error: no ``{"error": "partial"}`` (the external contract's part is in
  tests/unit/security/test_external_contract.py).
Mutation: mapping a timeout back to ``unavailable`` turns these red.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastmcp.exceptions import ToolError

from src.core.errors import BackendUnavailableError, ToolTimeoutError


@pytest.fixture(autouse=True)
def audit_path(tmp_path, monkeypatch):
    """No test writes the live logs/audit.jsonl."""
    from src.security import tool_errors

    path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(path))
    return path


def _entries(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


# ── the shared vocabulary ─────────────────────────────────────────────────────────────────────────────────────────


def test_the_vocabulary_by_http_status_adds_timeout_for_504_only():
    from src.security.tool_errors import coarse_error

    assert {s: coarse_error(s) for s in (400, 401, 403, 404, 409, 422, 429, 500, 502, 503, 504)} == {
        400: "invalid_request", 401: "unauthorized", 403: "forbidden", 404: "not_found", 409: "invalid_request",
        422: "invalid_request", 429: "rate_limited", 500: "internal_error", 502: "unavailable", 503: "unavailable",
        504: "timeout"}


def test_the_error_codes_are_the_seven_plus_timeout_and_partial_is_not_one():
    from src.security.tool_errors import COARSE_HTTP_STATUS

    assert set(COARSE_HTTP_STATUS) == {"invalid_request", "unauthorized", "forbidden", "not_found", "rate_limited",
                                       "unavailable", "internal_error", "timeout"}
    assert COARSE_HTTP_STATUS["timeout"] == 504, "the REST route answers a timeout with 504"
    assert "partial" not in COARSE_HTTP_STATUS, "partial is a status, never an error (OQ#94)"


# ── the Admin path: a backend 504 and a dispatcher timeout ────────────────────────────────────────────────────────


# v0.706 correction (AC-ETDI-1.0.715, orchestrator 2026-12-10): coarse words are the dormant external contract's only;
# the Admin path fails with the internal detail, the audit keeps the coarse code.
def test_a_backend_504_fails_with_its_body_plus_a_timeout_audit_code(audit_path):
    from src.core.errors import BackendErrorResult
    from src.security.tool_errors import checked

    body = {"error": "ring 2 exceeded 30000 ms on neo4j"}
    with pytest.raises(BackendErrorResult) as failed:
        checked(body, status_code=504, tool="hybrid_search")
    assert (failed.value.status_code, failed.value.body) == (504, body)
    entry = _entries(audit_path)[-1]
    assert entry["error_code"] == "timeout" and "neo4j" in entry["error_detail"]


@pytest.mark.parametrize("status", [502, 503])
def test_a_backend_502_or_503_fails_with_its_body(status):
    from src.core.errors import BackendErrorResult
    from src.security.tool_errors import checked

    with pytest.raises(BackendErrorResult) as failed:
        checked({"error": "down"}, status_code=status, tool="hybrid_search")
    assert (failed.value.status_code, failed.value.body) == (status, {"error": "down"})


@pytest.mark.asyncio
@pytest.mark.parametrize(("exc", "coarse"), [
    (ToolTimeoutError("hybrid_search", 30.0), "timeout"),
    (BackendUnavailableError("unified-search-rs", "HTTP 503"), "unavailable"),
    (BackendUnavailableError("unified-search-rs", "HTTP 429"), "rate_limited"),
], ids=["timeout", "503", "429"])
@pytest.mark.parametrize("external", [False, True], ids=["admin", "external"])
async def test_a_dispatcher_exception_fails_the_call_with_its_detail_on_admin_and_its_coarse_code_external(
        exc, coarse, external, audit_path):
    from src.security.tool_errors import coarse_errors

    @coarse_errors("hybrid_search", external=external)
    async def handler():
        raise exc

    with pytest.raises(ToolError) as caught:
        await handler()
    assert str(caught.value) == (coarse if external else str(exc))
    assert _entries(audit_path)[-1]["error_code"] == coarse


@pytest.mark.asyncio
async def test_an_admin_mcp_call_that_times_out_is_an_error_naming_the_timeout():
    from fastmcp import Client

    from src.server import create_mcp_server
    from src.security.output_sanitizer import OutputSanitizer
    from src.tool_registry import ToolRegistry

    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(side_effect=ToolTimeoutError("hybrid_search", 30.0))
    from pathlib import Path

    registry = ToolRegistry(Path(__file__).resolve().parents[3] / "config" / "tools.yaml")
    async with Client(create_mcp_server(registry, dispatcher, OutputSanitizer())) as client:
        result = await client.call_tool("hybrid_search", {"query": "fencing tokens"}, raise_on_error=False)

    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert result.is_error and text == "Tool 'hybrid_search' timed out after 30.0s", text


def test_an_admin_rest_call_that_times_out_answers_504_naming_the_timeout():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.core.config import Settings
    from src.tool_dispatcher import ToolDispatcher
    from src.tools_rest_api import create_tools_router

    dispatcher = ToolDispatcher(Settings(), admin=True)
    dispatcher.dispatch = AsyncMock(side_effect=ToolTimeoutError("hybrid_search", 30.0))
    app = FastAPI()
    app.include_router(create_tools_router(dispatcher))
    resp = TestClient(app, raise_server_exceptions=False).post("/api/v1/tools/hybrid_search",
                                                               json={"query": "fencing tokens"})
    assert (resp.status_code, resp.json()) == (504, {"error": "Tool 'hybrid_search' timed out after 30.0s"})


# ── one vocabulary: both paths map a timeout the same way ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("status", [502, 503, 504])
def test_the_admin_path_keeps_the_body_while_the_external_contract_coarsens(status):
    from src.core.errors import BackendErrorResult
    from src.security import external_contract, tool_errors

    body = {"error": "backend text"}
    with pytest.raises(BackendErrorResult) as admin:
        tool_errors.checked(dict(body), status_code=status, tool="hybrid_search")
    assert admin.value.body == body
    external = external_contract.project(dict(body), status_code=status, tool="hybrid_search")
    assert external == {"error": "timeout" if status == 504 else "unavailable"}
    assert external_contract.coarse_error is tool_errors.coarse_error
    assert external_contract.coarse_errors is tool_errors.coarse_errors
