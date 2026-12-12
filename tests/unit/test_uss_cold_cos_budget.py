"""ETDI-1.0.3129 RED (mcp-gateway, AC-ETDI-1.0.725; f-5 ruling ETDI v0.894: option (a), derived): a USS-RS route that
may wake a cold COS gets a budget covering USS's own cold path — COS connect + the HWC wake wait + the first-embed
budget — read from the gateway setting USS_COLD_PATH_TIMEOUT_SECONDS, defaulted from those USS numbers.

Measured (NOTES/gateway-cold-cos-3129-2026-12-12): with the 30 s route timeout, 5 concurrent semantic_search callers
during a 30 s COS cold wake all got "Circuit open for 'semantic-search'" at 30.6 s; one caller succeeded only on a
retry. Time is faked: the stub backend answers 31 s after the request, so a client whose read budget is under 31 s
sees httpx.ReadTimeout at once, as a real one would at its deadline. No live service is contacted: auto-start and the
activity report are stubbed off."""
from pathlib import Path

import httpx
import pytest
from fastmcp import Client

import src.tool_dispatcher as td
from src.core.config import (USS_COS_CONNECT_TIMEOUT_MS, USS_COS_FIRST_EMBED_TIMEOUT_MS, USS_COS_WAKE_WAIT_SECS,
                             Settings)
from src.security.output_sanitizer import OutputSanitizer
from src.server import create_mcp_server
from src.tool_dispatcher import ToolDispatcher
from src.tool_registry import ToolRegistry

CONFIG = Path(__file__).resolve().parents[2] / "config" / "tools.yaml"
BACKEND_ANSWERS_AFTER_S = 31.0
# every gateway tool whose USS-RS route encodes a query through COS (routes::query_vector / routes/embed.rs)
COS_EMBEDDING_TOOLS = ["semantic_search", "hybrid_search", "knowledge_search", "knowledge_refine", "find_code_pattern",
                       "pattern_search", "diagram_search", "uss_ring_search", "uss_embed"]


def test_the_default_is_uss_cold_path_sum():
    expected = (USS_COS_CONNECT_TIMEOUT_MS + USS_COS_WAKE_WAIT_SECS * 1000 + USS_COS_FIRST_EMBED_TIMEOUT_MS) / 1000
    assert Settings().USS_COLD_PATH_TIMEOUT_SECONDS == expected


@pytest.mark.parametrize("tool", COS_EMBEDDING_TOOLS)
def test_cos_embedding_routes_use_the_setting(tool):
    settings = Settings(USS_COLD_PATH_TIMEOUT_SECONDS=200.0)
    assert ToolDispatcher(settings).routes[tool].timeout == 200.0


def test_other_uss_routes_keep_the_default_budget():
    routes = ToolDispatcher(Settings(USS_COLD_PATH_TIMEOUT_SECONDS=200.0)).routes
    assert routes["graph_operation"].timeout == td.SLA_TIMEOUT


async def test_semantic_search_waits_out_a_cold_wake_on_its_first_attempt(monkeypatch):
    attempts: list[float] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        read_budget = request.extensions["timeout"]["read"]
        attempts.append(read_budget)
        if read_budget is not None and read_budget < BACKEND_ANSWERS_AFTER_S:
            raise httpx.ReadTimeout("backend still waking COS", request=request)
        return httpx.Response(200, json={"results": [], "total": 0})

    async def no_activity(service_name, activity_url=None):  # never the live lifecycle daemon (:8079)
        return None
    monkeypatch.setattr(td, "_report_activity", no_activity)
    dispatcher = ToolDispatcher(Settings())
    dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    async def no_auto_start(service_name, base_url):
        return False
    dispatcher._try_auto_start = no_auto_start
    dispatcher._retry_base_delay = 0.0
    server = create_mcp_server(ToolRegistry(CONFIG), dispatcher, OutputSanitizer())
    async with Client(server) as client:
        result = await client.call_tool("semantic_search", {"query": "cold cos", "source": "all", "top_k": 3},
                                        raise_on_error=False)
    breaker = dispatcher._cb_registry.get(str(td._TOOL_SERVICE_NAMES["semantic_search"]))
    assert (result.is_error, len(attempts), breaker.failure_count) == (False, 1, 0), (result, attempts)
