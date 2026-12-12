"""ETDI-1.0.2987 RED (mcp-gateway, AC-ETDI-1.0.730, §9 OQ#125 DECIDED option 4, R5): the admin gateway exposes USS-RS's
named graph operations and retires the raw-Cypher tools.

- ``graph_operation(operation, params)`` posts ``{"operation", "params"}`` to USS-RS ``POST /v1/graph/operations``
  (unified-search-rs 7fc619b, the contract in the ETDI notes' uss-oq125-ops-2026-12-12/CONTRACT.md); ``operation`` is
  one of the ten named operations, anything else is refused before any backend call; the answer still passes the
  seeding-signature filter (AC-ETDI-1.0.584).
- ``graph_query`` and ``uss_graph_query`` (their route, POST /v1/graph/query, is gone) are unregistered everywhere, and
  a call to either — over MCP or the REST tools route — answers the retired error naming ``graph_operation`` and the
  operations, reaching no backend (RETIRED_TOOLS, AC-ETDI-1.0.501). No live port is dialled.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
RETIRED = ["graph_query", "uss_graph_query"]
NEW = "graph_operation"
OPERATIONS = ["traverse", "chapter_neighbours", "concept_prerequisites", "chapter_passages", "chapter_lookup",
              "concept_lookup", "find_by_text", "nodes_by_property", "graph_counts", "schema_summary"]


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


def _dispatcher(body: dict | None = None):
    from src.core.config import Settings
    from src.tool_dispatcher import DispatchResult, ToolDispatcher

    dispatcher = ToolDispatcher(Settings(), admin=True)
    dispatcher.dispatch = AsyncMock(return_value=DispatchResult(
        status_code=200, body=body if body is not None else {"operation": "find_by_text", "count": 0, "records": []},
        headers={}, elapsed_ms=1.0))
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


# ── the new tool ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_graph_operation_is_registered_and_routes_to_the_operations_route():
    from src import server, tool_registry
    from src.core.config import Settings

    names = {t["name"] for t in yaml.safe_load((ROOT / "config" / "tools.yaml").read_text())["tools"]}
    assert NEW in names
    assert NEW in _registry().tool_names()
    assert NEW in tool_registry._INPUT_MODELS
    assert NEW in server._HANDLER_FACTORIES
    route = _dispatcher().get_route(NEW)
    assert route is not None and route.path == "/v1/graph/operations" and route.method == "POST"
    assert route.base_url == Settings().UNIFIED_SEARCH_RS_URL


@pytest.mark.asyncio
async def test_an_mcp_call_sends_the_operation_and_its_params_and_filters_signatures():
    from fastmcp import Client

    dispatcher = _dispatcher({"operation": "chapter_lookup", "count": 1,
                              "records": [{"chapter": {"chapter_id": "c1", "title": "Repository Pattern", "minhash": [1, 2]}}]})
    params = {"chapter_id": "c1"}
    async with Client(_mcp(dispatcher)) as client:
        result = await client.call_tool(NEW, {"operation": "chapter_lookup", "params": params})

    dispatcher.dispatch.assert_awaited_once_with(NEW, {"operation": "chapter_lookup", "params": params})
    body = result.data if result.data is not None else result.structured_content
    # without_signatures cleans column values at any depth and keeps the row's own column names (signature_filter.py)
    assert body["records"] == [{"chapter": {"chapter_id": "c1", "title": "Repository Pattern"}}], "signature properties dropped"


@pytest.mark.asyncio
async def test_an_operation_with_no_params_sends_an_empty_object():
    from fastmcp import Client

    dispatcher = _dispatcher()
    async with Client(_mcp(dispatcher)) as client:
        await client.call_tool(NEW, {"operation": "schema_summary"})
    dispatcher.dispatch.assert_awaited_once_with(NEW, {"operation": "schema_summary", "params": {}})


@pytest.mark.asyncio
async def test_an_unknown_operation_is_refused_naming_the_operations_before_any_backend_call():
    from fastmcp import Client

    dispatcher = _dispatcher()
    async with Client(_mcp(dispatcher)) as client:
        result = await client.call_tool(NEW, {"operation": "raw_cypher", "params": {}}, raise_on_error=False)
    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert result.is_error and "find_by_text" in text, text
    dispatcher.dispatch.assert_not_awaited()


# ── the old tools are retired ─────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("tool", RETIRED)
def test_not_registered_anywhere(tool):
    from src import server, tool_registry

    names = {t["name"] for t in yaml.safe_load((ROOT / "config" / "tools.yaml").read_text())["tools"]}
    assert tool not in names
    assert tool not in _registry().tool_names()
    assert tool not in tool_registry._INPUT_MODELS
    assert tool not in server._HANDLER_FACTORIES
    assert _dispatcher().get_route(tool) is None


@pytest.mark.parametrize("tool", RETIRED)
def test_the_retired_text_names_graph_operation_and_every_operation(tool):
    from src.security import tool_errors

    assert tool in tool_errors.RETIRED_TOOLS
    text = tool_errors.retired_text(tool)
    assert NEW in text and all(op in text for op in OPERATIONS), text


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", RETIRED)
async def test_an_mcp_call_is_a_retired_error_naming_the_replacement(tool):
    from fastmcp import Client

    dispatcher = _dispatcher()
    async with Client(_mcp(dispatcher)) as client:
        result = await client.call_tool(tool, {"cypher": "MATCH (n) RETURN n LIMIT 1"}, raise_on_error=False)
    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert result.is_error and tool in text and "retired" in text and NEW in text, text
    dispatcher.dispatch.assert_not_awaited()


@pytest.mark.parametrize("tool", RETIRED)
def test_a_rest_call_is_a_retired_error_naming_the_replacement(tool):
    dispatcher = _dispatcher()
    resp = _rest(dispatcher).post(f"/api/v1/tools/{tool}", json={"cypher": "MATCH (n) RETURN n LIMIT 1"})
    assert resp.status_code == 410, resp.text
    text = resp.json()["error"]
    assert tool in text and "retired" in text and NEW in text, text
    dispatcher.dispatch.assert_not_awaited()
