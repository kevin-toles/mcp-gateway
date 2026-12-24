"""ETDI-1.0.3127 RED (mcp-gateway, AC-ETDI-1.0.762): the semantic_search protocol test's own contract — "if the backend
is down, returns backend error" — holds in-process: the real MCP server and dispatcher, the backend stubbed to 503 by
an httpx MockTransport, auto-start stubbed off (no HWC call). Today the shared call raises ToolError instead of
returning the error result, so the live test can only pass when live search works (OQ#125 window 3, 2026-12-12)."""
from pathlib import Path

import httpx
import pytest
from fastmcp import Client

from src.core.config import Settings
from src.security.output_sanitizer import OutputSanitizer
from src.server import create_mcp_server
import src.tool_dispatcher as td
from src.tool_dispatcher import ToolDispatcher
from src.tool_registry import ToolRegistry
from tests.integration.semantic_search_contract import call_semantic_search

CONFIG = Path(__file__).resolve().parents[2] / "config" / "tools.yaml"


@pytest.fixture
def backend_503_server():
    seen: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(503, json={"error": "not ready"})

    dispatcher = ToolDispatcher(Settings())
    dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    async def no_auto_start(service_name, base_url):  # never the live lifecycle daemon
        return False
    dispatcher._try_auto_start = no_auto_start
    dispatcher._retry_base_delay = 0.0
    return create_mcp_server(ToolRegistry(CONFIG), dispatcher, OutputSanitizer()), seen


async def test_a_backend_down_answer_is_a_valid_protocol_response(backend_503_server):
    server, seen = backend_503_server
    async with Client(server) as client:
        result = await call_semantic_search(client)
    assert seen and all(u.endswith("/v1/search/hybrid") for u in seen), seen
    assert result.is_error, result
    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert "semantic-search" in text and "503" in text, text


async def test_a_backend_answer_is_returned_as_is(monkeypatch):
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": [], "total": 0, "execution_status": "complete", "retrieval_outcome": "no_results"})

    async def no_activity(service_name, activity_url=None):  # a success reports activity to the live lifecycle daemon (:8079): never here
        return None
    monkeypatch.setattr(td, "_report_activity", no_activity)

    dispatcher = ToolDispatcher(Settings())
    dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    server = create_mcp_server(ToolRegistry(CONFIG), dispatcher, OutputSanitizer())
    async with Client(server) as client:
        result = await call_semantic_search(client)
    assert not result.is_error, result
