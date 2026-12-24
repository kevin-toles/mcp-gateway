"""ETDI-1.0.2714 RED (AC-ETDI-1.0.668, §9 OQ#118 (c), user 2026-12-08): ask rejects difficulty.

"every gateway entry point that took difficulty, bloom_tier_filter or bloom_tier_boost rejects it with one named
non-retryable 4xx unsupported-capability error; no gateway call sends tier_boost"; WBS .2714: "Must fail unless ask with
difficulty returns the named non-retryable 4xx unsupported-capability error, plus the ask description plus schema say
there is no difficulty control" (trade-offs 118-1, 118-6, 118-7, 118-11).

- over MCP, ``ask`` called with ``difficulty`` (any value, null included) fails the call (is_error) with the named error
  ``unsupported_capability`` naming the parameter and saying it is not retryable; nothing is dispatched; the audit
  outcome carries that code with a 4xx status;
- over the REST tools route the same call answers 400 ``{"error": "unsupported_capability", "parameter": "difficulty",
  "retryable": false, "message": <the MCP text>}`` — the same error, the same words — with no dispatch;
- the ask schema has no difficulty property and its description says there is no difficulty control;
- an ask without it sends neither ``bloom_tier_filter`` nor ``tier_boost``.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[3]
CODE = "unsupported_capability"
PARAM = "difficulty"
BODY = {"results": [], "total": 0, "execution_status": "complete", "retrieval_outcome": "no_results"}


@pytest.fixture(autouse=True)
def audit_path(tmp_path, monkeypatch):
    """No test writes the live logs/audit.jsonl."""
    from src.security import tool_errors

    path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(path))
    return path


def _dispatcher():
    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(status_code=200, elapsed_ms=1.0, body=dict(BODY)))
    return dispatcher


def _server(dispatcher):
    from src.security.output_sanitizer import OutputSanitizer
    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    return create_mcp_server(ToolRegistry(ROOT / "config" / "tools.yaml"), dispatcher, OutputSanitizer())


async def _mcp_call(arguments: dict):
    from fastmcp import Client

    dispatcher = _dispatcher()
    async with Client(_server(dispatcher)) as client:
        result = await client.call_tool("ask", arguments, raise_on_error=False)
    return result, " ".join(getattr(c, "text", "") for c in result.content), dispatcher


def _rest(admin: bool):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.core.config import Settings
    from src.tool_dispatcher import ToolDispatcher
    from src.tools_rest_api import create_tools_router

    dispatcher = ToolDispatcher(Settings(), admin=admin)
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(status_code=200, elapsed_ms=1.0, body=dict(BODY)))
    app = FastAPI()
    app.include_router(create_tools_router(dispatcher))
    return TestClient(app, raise_server_exceptions=False), dispatcher


def _assert_named_error(text: str, param: str) -> None:
    assert text.startswith(f"{CODE}: {param} is not supported"), text
    assert "not retryable" in text, text


# ── MCP ───────────────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["beginner", "advanced", None], ids=["beginner", "advanced", "null"])
async def test_an_mcp_ask_with_difficulty_fails_with_the_named_error_and_nothing_is_sent(value):
    result, text, dispatcher = await _mcp_call({"query": "recursion", PARAM: value})

    assert result.is_error, text
    _assert_named_error(text, PARAM)
    dispatcher.dispatch.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_audit_outcome_carries_the_named_code_with_a_4xx_status(audit_path):
    await _mcp_call({"query": "recursion", PARAM: "beginner"})

    entries = [json.loads(line) for line in audit_path.read_text().splitlines()]
    outcome = [e for e in entries if e.get("tool") == "mcp:tools/call:ask"]
    assert outcome, entries
    assert outcome[-1]["error_code"] == CODE, outcome[-1]
    assert 400 <= outcome[-1]["status_code"] < 500, outcome[-1]


# ── REST: the same error, the same words ──────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("admin", [True, False], ids=["admin", "non-admin"])
async def test_a_rest_ask_with_difficulty_is_a_400_with_the_same_named_error_and_no_dispatch(admin):
    _, mcp_text, _ = await _mcp_call({"query": "recursion", PARAM: "beginner"})
    client, dispatcher = _rest(admin)

    resp = client.post("/api/v1/tools/ask", json={"query": "recursion", PARAM: "beginner"})

    assert resp.status_code == 400, resp.text
    assert resp.json() == {"error": CODE, "parameter": PARAM, "retryable": False, "message": mcp_text}, resp.text
    _assert_named_error(resp.json()["message"], PARAM)
    dispatcher.dispatch.assert_not_awaited()


# ── no difficulty control on offer ────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_ask_schema_has_no_difficulty_property():
    from fastmcp import Client

    async with Client(_server(_dispatcher())) as client:
        tools = {t.name: t for t in await client.list_tools()}
    assert set(tools["ask"].inputSchema.get("properties", {})) == {"query", "max_results", "include_flagged_language"}  # AC-ETDI-1.0.619 (.2557): every search tool also takes include_flagged_language


def test_the_ask_description_says_there_is_no_difficulty_control():
    from src.tools.ask import create_handler

    handler = create_handler(_dispatcher())
    doc = inspect.getdoc(handler) or ""
    assert PARAM not in inspect.signature(handler).parameters
    assert "there is no difficulty control" in doc.lower(), doc
    assert "bloom" not in doc.lower(), "the description no longer claims a Bloom tier filter or boost"


@pytest.mark.asyncio
async def test_an_ask_without_it_sends_no_bloom_filter_and_no_tier_boost():
    from src.tools.ask import create_handler

    dispatcher = _dispatcher()
    await create_handler(dispatcher)(query="recursion")

    dispatcher.dispatch.assert_awaited_once()
    payload = dispatcher.dispatch.await_args.args[1]
    assert "bloom_tier_filter" not in payload
    assert "tier_boost" not in payload


# ── follow-up: ask's registered input model (tool_registry "ask": AskInput) ──────────────────────────────────────────


def test_the_ask_input_model_has_no_difficulty_field():
    from src.models.schemas import AskInput

    assert PARAM not in AskInput.model_fields
    assert PARAM not in AskInput.model_json_schema()["properties"]


@pytest.mark.parametrize("value", ["beginner", None], ids=["beginner", "null"])
def test_the_ask_input_model_refuses_difficulty_with_the_named_error(value):
    from src.core.errors import UnsupportedCapabilityError
    from src.models.schemas import AskInput

    with pytest.raises(UnsupportedCapabilityError) as caught:
        AskInput(query="recursion", **{PARAM: value})
    assert caught.value.parameter == PARAM
    _assert_named_error(str(caught.value), PARAM)
