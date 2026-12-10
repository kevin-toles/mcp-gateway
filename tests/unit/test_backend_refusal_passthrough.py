"""ETDI-1.0.2941 RED (AC-ETDI-1.0.712): a backend's deliberate refusal reaches the caller with its code plus reason.

Found landing SAS e90251a plus mcp-gateway cb0b375 (coordinator sas-gw-land, 2026-12-10): live SAS has no intake root,
so sa_detect_patterns with a source_snapshot gets SAS's ``503 {"code":"intake_disabled","error":"this SAS has no intake
root (STRUCT_ANALYZER_INTAKE_ROOT)"}``. The dispatcher treats every 503 as a transient transport failure: it retries,
counts each try against the circuit breaker, tries an HWC auto-start, then raises BackendUnavailableError, so the
caller saw ``502 Tool 'sa_detect_patterns' dispatch failed: Backend unavailable: struct-analyzer — HTTP 503`` and
never the refusal. Orchestrator ruling 2026-12-10: a deliberate refusal (an error status whose JSON body names an
error code) reaches the caller with its code plus reason; only real transport failures map to "backend unavailable".
The Admin service returns the full internal shape (BEH-11.11 step 8, v0.275) with a correct is_error.

Must fail unless:
- the dispatcher returns a structured 503 refusal as a DispatchResult (status plus body intact) after one request, with
  no retry, no HWC auto-start, plus no circuit-breaker failure counted (the backend answered; it is healthy);
- the MCP tool call fails (is_error) with the code plus reason in its message;
- the REST tools route answers with the backend's status plus the refusal body (AC-ETDI-1.0.465 envelope).
A bare 503 with no JSON error code is still a transport-like failure (guard, unchanged). No live port: every call goes
to an httpx MockTransport.
"""

from __future__ import annotations

import json

import httpx
import pytest

from src.core.config import Settings
from src.core.errors import BackendUnavailableError
from src.security.output_sanitizer import OutputSanitizer
from src.tool_dispatcher import ToolDispatcher

REFUSAL = {"code": "intake_disabled", "error": "this SAS has no intake root (STRUCT_ANALYZER_INTAKE_ROOT)"}
SNAPSHOT = {"url": "https://example.invalid/r", "commit": "0" * 40}


@pytest.fixture(autouse=True)
def audit_path(tmp_path, monkeypatch):
    """No test writes the live logs/audit.jsonl."""
    from src.security import tool_errors

    path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(path))
    return path


def _dispatcher(responder, calls: list) -> ToolDispatcher:
    def record(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return responder()

    dispatcher = ToolDispatcher(Settings())
    dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(record))

    async def no_auto_start(service_name, base_url):   # an auto-start is a transport-failure path only
        calls.append(f"auto-start {service_name}")
        return False

    dispatcher._try_auto_start = no_auto_start

    async def no_delay(*args, **kwargs):
        return None

    dispatcher._retry_delay = no_delay
    return dispatcher


def _refusal() -> httpx.Response:
    return httpx.Response(503, json=REFUSAL)


@pytest.mark.asyncio
async def test_a_structured_503_refusal_comes_back_once_with_its_body():
    calls: list = []
    dispatcher = _dispatcher(_refusal, calls)

    result = await dispatcher.dispatch("sa_detect_patterns", {"source_snapshot": SNAPSHOT})

    assert result.status_code == 503
    assert result.body == REFUSAL
    assert calls == ["/v1/analysis/patterns"], calls   # one request: no retry, no auto-start


@pytest.mark.asyncio
async def test_refusals_do_not_open_the_circuit_breaker():
    calls: list = []
    dispatcher = _dispatcher(_refusal, calls)

    for _ in range(12):   # well past any breaker threshold
        result = await dispatcher.dispatch("sa_detect_patterns", {"source_snapshot": SNAPSHOT})
        assert result.status_code == 503

    assert calls.count("/v1/analysis/patterns") == 12


@pytest.mark.asyncio
async def test_a_bare_503_is_still_backend_unavailable():
    calls: list = []
    dispatcher = _dispatcher(lambda: httpx.Response(503, text="Service Unavailable"), calls)

    with pytest.raises(BackendUnavailableError):
        await dispatcher.dispatch("sa_detect_patterns", {"source_snapshot": SNAPSHOT})


@pytest.mark.asyncio
async def test_the_mcp_call_fails_with_the_code_plus_reason():
    """Through the Admin MCP server itself (the surface an agent calls), not the bare handler."""
    from pathlib import Path

    from fastmcp import Client

    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    calls: list = []
    dispatcher = _dispatcher(_refusal, calls)
    root = Path(__file__).resolve().parents[2]
    server = create_mcp_server(ToolRegistry(root / "config" / "tools.yaml"), dispatcher, OutputSanitizer())
    async with Client(server) as client:
        result = await client.call_tool("sa_detect_patterns", {"source_snapshot": SNAPSHOT}, raise_on_error=False)
    text = " ".join(getattr(c, "text", "") or "" for c in result.content)

    assert result.is_error, text
    assert "intake_disabled" in text
    assert "no intake root" in text


def test_the_rest_route_answers_with_the_backend_status_plus_the_refusal():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.tools_rest_api import create_tools_router

    calls: list = []
    dispatcher = _dispatcher(_refusal, calls)
    app = FastAPI()
    app.include_router(create_tools_router(dispatcher))
    client = TestClient(app, raise_server_exceptions=False)

    response = client.post("/api/v1/tools/sa_detect_patterns", json={"source_snapshot": SNAPSHOT})

    assert response.status_code == 503, response.text
    body = response.json()
    assert body["status_code"] == 503
    assert body["body"]["code"] == "intake_disabled"
    assert "no intake root" in json.dumps(body)
