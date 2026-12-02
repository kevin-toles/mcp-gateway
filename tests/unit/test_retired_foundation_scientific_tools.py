"""ETDI-1.0.2174 RED (AC-ETDI-1.0.501, §9 OQ#124 closed, design v0.370): the gateway tools ``foundation_search`` and
``uss_scientific_search`` are unregistered. Their USS-RS routes (/v1/search/foundation, /v1/search/scientific) were
retired in v0.22; theory is searched through the ring route, ``uss_ring_search(scope="theory")``.

- Neither tool is registered: not in config/tools.yaml, the registry's input models, the server's handler table, the
  dispatcher's route table, the MCP tool list or the REST tool list.
- An agent that still calls either one gets a clear "retired" error naming the replacement — over MCP and over the
  REST tools route — and nothing reaches a backend. Never a silent failure, never a bare "unknown tool".
- Neither is a search tool held to the OQ#94 status contract (SEARCH_TOOLS) nor a USS handler tool (HANDLER_TOOLS).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
RETIRED = ["foundation_search", "uss_scientific_search"]
REPLACEMENT = 'uss_ring_search(scope="theory")'


@pytest.fixture(autouse=True)
def audit_path(tmp_path, monkeypatch):
    """No test writes the live logs/audit.jsonl."""
    from src.security import tool_errors

    path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(path))
    return path


def _registry():
    from src.tool_registry import ToolRegistry

    return ToolRegistry(ROOT / "config" / "tools.yaml")


def _dispatcher():
    from src.core.config import Settings
    from src.tool_dispatcher import ToolDispatcher

    dispatcher = ToolDispatcher(Settings(), admin=True)
    dispatcher.dispatch = AsyncMock()
    return dispatcher


def _mcp(dispatcher):
    from src.security.output_sanitizer import OutputSanitizer
    from src.server import create_mcp_server

    return create_mcp_server(_registry(), dispatcher, OutputSanitizer())


def _rest(dispatcher):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.tools_rest_api import create_tools_router

    app = FastAPI()
    app.include_router(create_tools_router(dispatcher))
    return TestClient(app, raise_server_exceptions=False)


# ── not registered ────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("tool", RETIRED)
def test_not_in_the_tools_config(tool):
    names = {t["name"] for t in yaml.safe_load((ROOT / "config" / "tools.yaml").read_text())["tools"]}
    assert tool not in names


@pytest.mark.parametrize("tool", RETIRED)
def test_not_in_the_registry_or_the_server_handler_table(tool):
    from src import server, tool_registry

    assert tool not in _registry().tool_names()
    assert tool not in tool_registry._INPUT_MODELS
    assert tool not in server._HANDLER_FACTORIES


@pytest.mark.parametrize("tool", RETIRED)
def test_no_dispatcher_route(tool):
    assert _dispatcher().get_route(tool) is None


@pytest.mark.asyncio
async def test_not_in_the_mcp_tool_list():
    from fastmcp import Client

    async with Client(_mcp(_dispatcher())) as client:
        names = {t.name for t in await client.list_tools()}
    assert "uss_ring_search" in names
    assert not set(RETIRED) & names


def test_not_in_the_rest_tool_list():
    names = {t["name"] for t in _rest(_dispatcher()).get("/api/v1/tools/").json()["tools"]}
    assert not set(RETIRED) & names


@pytest.mark.parametrize("tool", RETIRED)
def test_not_a_search_or_handler_tool(tool):
    from src.security import tool_errors

    assert tool not in tool_errors.SEARCH_TOOLS
    assert tool not in tool_errors.HANDLER_TOOLS


# ── a call is a clear retired error naming the replacement ────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", RETIRED)
async def test_an_mcp_call_is_a_retired_error_naming_the_replacement(tool):
    from fastmcp import Client

    dispatcher = _dispatcher()
    async with Client(_mcp(dispatcher)) as client:
        result = await client.call_tool(tool, {"query": "queueing theory"}, raise_on_error=False)

    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert result.is_error
    assert tool in text and "retired" in text and REPLACEMENT in text, text
    dispatcher.dispatch.assert_not_awaited()


@pytest.mark.parametrize("tool", RETIRED)
def test_a_rest_call_is_a_retired_error_naming_the_replacement(tool):
    dispatcher = _dispatcher()
    resp = _rest(dispatcher).post(f"/api/v1/tools/{tool}", json={"query": "queueing theory"})

    assert resp.status_code == 410, resp.text
    text = resp.json()["error"]
    assert tool in text and "retired" in text and REPLACEMENT in text, text
    dispatcher.dispatch.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", RETIRED)
async def test_a_retired_call_is_audited_as_an_error(tool, audit_path):
    import json

    from fastmcp import Client

    async with Client(_mcp(_dispatcher())) as client:
        await client.call_tool(tool, {"query": "queueing theory"}, raise_on_error=False)

    entries = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert any(e.get("tool") == f"mcp:tools/call:{tool}" and e.get("status") == "error" for e in entries)


# ── the replacement exists ────────────────────────────────────────────────────────────────────────────────────────


def test_the_replacement_takes_scope_theory():
    from src.models.schemas import USSRingSearchInput

    assert USSRingSearchInput(q="queueing theory", scope="theory").scope == "theory"
    assert "uss_ring_search" in _registry().tool_names()
