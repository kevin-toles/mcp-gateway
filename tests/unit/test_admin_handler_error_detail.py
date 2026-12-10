"""ETDI-1.0.2951 RED (AC-ETDI-1.0.715): on the Admin service the 13 USS handler tools fail with the internal detail.

Orchestrator triage 2026-12-10: ``coarse_errors`` plus ``checked`` (BEH-11.11 step 8, v0.252) coarsen a USS-RS error to
``unavailable`` / ``internal_error`` / ``rate_limited``. That rule belongs to the external contract, dormant since B1
(a) (v0.275, Phase 2); the Admin service returns the full internal shape and keeps only the safety rules (no crash or
library text, a correct is_error). So on Admin a USS handler with a backend error must fail (is_error) carrying the
internal detail — the backend's body, or the dispatcher's own message naming the service — while the coarse form stays
available to the external contract only.

Must fail unless, for every handler tool on the Admin MCP server: a USS-RS error status fails the call with the body's
text; a dispatcher BackendUnavailableError fails it naming the service plus status; the REST tools route answers a
USS-RS error with the backend's status plus body (AC-ETDI-1.0.465); and ``coarse_errors(tool, external=True)`` still
coarsens. Mocked dispatcher only, no live port.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core.errors import BackendUnavailableError
from src.security.output_sanitizer import OutputSanitizer
from src.security.tool_errors import HANDLER_TOOLS

ROOT = Path(__file__).resolve().parents[2]
MARKER = "qdrant collection chapters timed out after 30s"
BODY = {"error": MARKER}
ARGS: dict[str, dict] = {
    "ask": {"query": "what is a monad"}, "search_in": {"source": "textbooks", "query": "monad"},
    "semantic_search": {"query": "monad"}, "hybrid_search": {"query": "monad"}, "knowledge_search": {"query": "monad"},
    "knowledge_refine": {"query": "monad"}, "find_code_pattern": {"query": "monad"}, "pattern_search": {"query": "monad"},
    "diagram_search": {"query": "monad"}, "uss_ring_search": {"q": "monad"},
    "graph_traverse": {"start_nodes": ["n1"]}, "uss_graph_traverse": {"start_node": "n1"},
    "uss_hydrate": {"ids": ["not-a-point-id"]},
}


@pytest.fixture(autouse=True)
def audit_path(tmp_path, monkeypatch):
    from src.security import tool_errors

    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(tmp_path / "audit.jsonl"))


def _dispatcher(status: int = 502, raises: Exception | None = None):
    dispatcher = MagicMock()
    if raises is not None:
        dispatcher.dispatch = AsyncMock(side_effect=raises)
    else:
        dispatcher.dispatch = AsyncMock(return_value=MagicMock(status_code=status, body=json.loads(json.dumps(BODY)),
                                                               headers={}, elapsed_ms=1.0))
    return dispatcher


async def _call(tool: str, dispatcher):
    from fastmcp import Client

    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    server = create_mcp_server(ToolRegistry(ROOT / "config" / "tools.yaml"), dispatcher, OutputSanitizer())
    async with Client(server) as client:
        result = await client.call_tool(tool, ARGS[tool], raise_on_error=False)
    return result, " ".join(getattr(c, "text", "") or "" for c in result.content)


def test_every_handler_tool_is_covered():
    assert set(ARGS) == set(HANDLER_TOOLS)


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", sorted(HANDLER_TOOLS))
async def test_a_uss_error_fails_the_admin_call_with_the_backend_body(tool):
    result, text = await _call(tool, _dispatcher(502))
    assert result.is_error, text[:300]
    assert MARKER in text, f"{tool}: coarsened on Admin: {text[:300]}"


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", sorted(HANDLER_TOOLS))
async def test_a_dispatcher_failure_fails_the_admin_call_naming_the_service(tool):
    result, text = await _call(tool, _dispatcher(raises=BackendUnavailableError("semantic-search", "HTTP 503")))
    assert result.is_error, text[:300]
    assert "semantic-search" in text and "HTTP 503" in text, f"{tool}: coarsened on Admin: {text[:300]}"


def test_the_rest_route_answers_a_uss_error_with_its_status_plus_body():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.core.config import Settings
    from src.tool_dispatcher import ToolDispatcher
    from src.tools_rest_api import create_tools_router

    dispatcher = ToolDispatcher(Settings())
    dispatcher.dispatch = _dispatcher(502).dispatch
    app = FastAPI()
    app.include_router(create_tools_router(dispatcher))
    resp = TestClient(app, raise_server_exceptions=False).post("/api/v1/tools/semantic_search", json={"query": "monad"})
    assert resp.status_code == 502, resp.text
    assert MARKER in resp.text, resp.text


@pytest.mark.asyncio
async def test_the_external_contract_still_coarsens():
    from fastmcp.exceptions import ToolError

    from src.security import tool_errors

    @tool_errors.coarse_errors("semantic_search", external=True)
    async def handler():
        raise BackendUnavailableError("semantic-search", "HTTP 503")

    with pytest.raises(ToolError) as exc_info:
        await handler()
    assert str(exc_info.value) == "unavailable"
