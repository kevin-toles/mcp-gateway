"""ETDI-1.0.2423 RED (AC-ETDI-1.0.555, design v0.505): the REST raw-dispatch path runs the tool's own input model.

AC-.555: "Every REST tool call runs the tool's own input model before dispatch: a body that fails it answers 400
invalid_request naming no field (AC-.452, BEH-11.11 step 8) with the validation text in the audit plus nothing
dispatched, while a valid body is dispatched as the model normalised it — for the raw-dispatched tools too, not only the
handler tools AC-.443 plus AC-.452 cover".

Measured read-only at 7ddbc38: of the 66 REST tools, 51 non-handler tools went from _normalize_rest_payload straight to
dispatcher.dispatch with their _INPUT_MODELS model never run, skipping graph_query's Cypher write guard among others.

Must fail unless a raw-dispatched tool whose body fails its model answers 400 {"error":"invalid_request"} naming no
field, with the validation text in the audit entry plus no dispatch: graph_query with a Cypher write keyword
(validate_cypher_field), a2a_cancel_task with {} (a missing required field), plus a sanitizer case where a null byte is
stripped before dispatch; a valid body dispatches the model-normalised payload. Mutation check: removing the model step
turns it red.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest


@pytest.fixture(autouse=True)
def audit_path(tmp_path, monkeypatch):
    """No test writes the live logs/audit.jsonl."""
    from src.security import tool_errors

    path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(path))
    return path


def _rest(admin: bool = False):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.core.config import Settings
    from src.tool_dispatcher import ToolDispatcher
    from src.tools_rest_api import create_tools_router

    dispatcher = ToolDispatcher(Settings(), admin=admin)
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(status_code=200, elapsed_ms=1.0, body={"ok": True}))
    app = FastAPI()
    app.include_router(create_tools_router(dispatcher))
    return TestClient(app, raise_server_exceptions=False), dispatcher


def _entries(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _sent(dispatcher) -> dict:
    dispatcher.dispatch.assert_awaited_once()
    call = dispatcher.dispatch.await_args
    return call.kwargs.get("payload", call.args[1] if len(call.args) > 1 else None)


def test_the_cases_are_raw_dispatched_tools():
    """Every tool below goes the raw path: not a handler tool, not a local handler."""
    from src.security.tool_errors import HANDLER_TOOLS
    from src.tool_registry import _INPUT_MODELS

    for tool in ("graph_operation", "a2a_cancel_task", "llm_complete", "audit_corpus_search"):
        assert tool not in HANDLER_TOOLS and tool in _INPUT_MODELS


# ── a body that fails its model: 400 invalid_request naming no field, the text audited, nothing dispatched ─────────


@pytest.mark.parametrize("admin", [False, True], ids=["non-admin", "admin"])
@pytest.mark.parametrize(("tool", "body", "audited"), [
    # ETDI-1.0.2988 (OQ#125 option 4): graph_query is retired; Cypher sent as an operation fails graph_operation's model
    ("graph_operation", {"operation": "MATCH (n:Concept) DETACH DELETE n"}, "operation must be one of"),
    ("a2a_cancel_task", {}, "task_id"),
], ids=["cypher-as-operation", "missing-required"])
def test_a_body_failing_its_model_is_a_coarse_400_audited_and_not_dispatched(tool, body, audited, admin, audit_path):
    client, dispatcher = _rest(admin)
    resp = client.post(f"/api/v1/tools/{tool}", json=body)

    assert (resp.status_code, resp.json()) == (400, {"error": "invalid_request"}), resp.text
    assert audited not in resp.text and "cypher" not in resp.text, "the visible error names no field (AC-.452)"
    dispatcher.dispatch.assert_not_awaited()
    [entry] = [e for e in _entries(audit_path) if e.get("tool") == tool]
    assert entry["error_code"] == "invalid_request" and audited in entry["error_detail"], entry


# ── a valid body is dispatched as the model normalised it ─────────────────────────────────────────────────────────


def test_a_null_byte_is_stripped_before_dispatch():
    client, dispatcher = _rest()
    resp = client.post("/api/v1/tools/llm_complete", json={"prompt": "explain fencing\u0000 tokens"})

    assert resp.status_code == 200, resp.text
    # ETDI-1.0.2430 (AC-.557): llm_complete reaches its backend through its handler, in the OpenAI-shaped request
    assert _sent(dispatcher)["messages"][-1]["content"] == "explain fencing tokens"


def test_a_valid_body_dispatches_the_model_normalised_payload():
    client, dispatcher = _rest()
    resp = client.post("/api/v1/tools/audit_corpus_search", json={"query": "circuit breaker", "limit": 5})

    assert resp.status_code == 200, resp.text
    payload = _sent(dispatcher)
    assert payload["query"] == "circuit breaker"
    assert payload["top_k"] == 5, "the model's limit -> top_k normalisation is what is sent"


def test_a_valid_operation_dispatches_as_sent():
    client, dispatcher = _rest()
    resp = client.post("/api/v1/tools/graph_operation", json={"operation": "chapter_lookup", "params": {"chapter_id": "c1"}})

    assert resp.status_code == 200, resp.text
    assert _sent(dispatcher) == {"operation": "chapter_lookup", "params": {"chapter_id": "c1"}}


def test_a_key_the_tool_does_not_declare_is_refused_never_dispatched(audit_path):
    """Restated by ETDI-1.0.2429 (AC-ETDI-1.0.557, v0.509): the REST raw path runs the tool's own handler, which takes
    no undeclared argument — refused as a coarse 400 like MCP and the handler tools, never silently dropped."""
    client, dispatcher = _rest()
    resp = client.post("/api/v1/tools/audit_corpus_search",
                       json={"query": "circuit breaker", "limit": 5, "not_a_field": "x"})

    assert (resp.status_code, resp.json()) == (400, {"error": "invalid_request"}), resp.text
    dispatcher.dispatch.assert_not_awaited()
    assert any("not_a_field" in e.get("error_detail", "") for e in _entries(audit_path))


# ── one payload contract per tool: REST sends what MCP sends (orchestrator, after 32bda4a) ─────────────────────────


@pytest.mark.asyncio
async def test_rest_and_mcp_send_the_same_payload_for_a_raw_tool():
    """graph_operation's MCP handler dispatches {operation, params}; the REST raw path sends the same dict, defaults
    included (params: {})."""
    from pathlib import Path

    from fastmcp import Client

    from src.security.output_sanitizer import OutputSanitizer
    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    client, rest_dispatcher = _rest()
    assert client.post("/api/v1/tools/graph_operation", json={"operation": "schema_summary"}).status_code == 200

    _, mcp_dispatcher = _rest()
    registry = ToolRegistry(Path(__file__).resolve().parents[2] / "config" / "tools.yaml")
    async with Client(create_mcp_server(registry, mcp_dispatcher, OutputSanitizer())) as mcp:
        await mcp.call_tool("graph_operation", {"operation": "schema_summary"})

    assert _sent(rest_dispatcher) == _sent(mcp_dispatcher) == {"operation": "schema_summary", "params": {}}
