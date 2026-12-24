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
import src.core.config as cfg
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


def test_the_default_is_uss_cold_path_sum_with_its_wake_request_slack():
    """f-5 v0.896: the margin is derived and stated — USS caps its HWC wake request at COS_WAKE_WAIT_SECS + 5 s
    (profile_encoder.rs `.timeout(Duration::from_secs(COS_WAKE_WAIT_SECS + 5))`), so USS's own worst case is
    1 + 125 + 15 = 141 s."""
    slack = getattr(cfg, "USS_COS_WAKE_REQUEST_SLACK_SECS", 0)
    assert slack == 5
    expected = (USS_COS_CONNECT_TIMEOUT_MS + (USS_COS_WAKE_WAIT_SECS + slack) * 1000
                + USS_COS_FIRST_EMBED_TIMEOUT_MS) / 1000
    assert Settings().USS_COLD_PATH_TIMEOUT_SECONDS == expected == 141.0


@pytest.mark.parametrize("tool", COS_EMBEDDING_TOOLS)
def test_cos_embedding_routes_use_the_setting(tool):
    settings = Settings(USS_COLD_PATH_TIMEOUT_SECONDS=200.0)
    assert ToolDispatcher(settings).routes[tool].timeout == 200.0


def test_other_uss_routes_keep_the_default_budget():
    routes = ToolDispatcher(Settings(USS_COLD_PATH_TIMEOUT_SECONDS=200.0)).routes
    assert routes["graph_operation"].timeout == td.SLA_TIMEOUT


def _server(monkeypatch, answers_after_s: float):
    """The real MCP server + dispatcher over a backend that answers ``answers_after_s`` after each request (time faked:
    a read budget below it is an immediate httpx.ReadTimeout). Returns (server, dispatcher, read budgets seen)."""
    attempts: list[float] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        read_budget = request.extensions["timeout"]["read"]
        attempts.append(read_budget)
        if read_budget is not None and read_budget < answers_after_s:
            raise httpx.ReadTimeout("backend still waking COS", request=request)
        return httpx.Response(200, json={"results": [], "total": 0, "execution_status": "complete", "retrieval_outcome": "no_results"})

    async def no_activity(service_name, activity_url=None):  # never the live lifecycle daemon (:8079)
        return None
    monkeypatch.setattr(td, "_report_activity", no_activity)
    dispatcher = ToolDispatcher(Settings())
    dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    async def no_auto_start(service_name, base_url):
        return False
    dispatcher._try_auto_start = no_auto_start
    dispatcher._retry_base_delay = 0.0
    return create_mcp_server(ToolRegistry(CONFIG), dispatcher, OutputSanitizer()), dispatcher, attempts


async def _call(client):
    return await client.call_tool("semantic_search", {"query": "cold cos", "source": "all", "top_k": 3},
                                  raise_on_error=False)


async def test_semantic_search_waits_out_a_cold_wake_on_its_first_attempt(monkeypatch):
    server, dispatcher, attempts = _server(monkeypatch, BACKEND_ANSWERS_AFTER_S)
    async with Client(server) as client:
        result = await _call(client)
    breaker = dispatcher._cb_registry.get(str(td._TOOL_SERVICE_NAMES["semantic_search"]))
    assert (result.is_error, len(attempts), breaker.failure_count) == (False, 1, 0), (result, attempts)


async def test_five_concurrent_callers_during_a_30s_wake_all_succeed_first_time(monkeypatch):
    """The measured failure: 5 callers during a 30 s spawn + 8.8 s first embed all got "Circuit open" at 30.6 s."""
    import asyncio
    server, dispatcher, attempts = _server(monkeypatch, 30.0 + 8.8)
    async with Client(server) as client:
        results = await asyncio.gather(*(_call(client) for _ in range(5)))
    breaker = dispatcher._cb_registry.get(str(td._TOOL_SERVICE_NAMES["semantic_search"]))
    assert ([r.is_error for r in results], len(attempts), breaker.failure_count, breaker.state.name) == \
        ([False] * 5, 5, 0, "CLOSED"), (results, attempts)


async def test_one_caller_during_a_60s_wake_succeeds_first_time(monkeypatch):
    server, dispatcher, attempts = _server(monkeypatch, 60.0 + 8.8)
    async with Client(server) as client:
        result = await _call(client)
    breaker = dispatcher._cb_registry.get(str(td._TOOL_SERVICE_NAMES["semantic_search"]))
    assert (result.is_error, len(attempts), breaker.failure_count) == (False, 1, 0), (result, attempts)


def _always(monkeypatch, outcome):
    """The real server + dispatcher over a backend whose every request ends in ``outcome(request)``."""
    attempts: list[float] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request.extensions["timeout"]["read"])
        return outcome(request)

    async def no_activity(service_name, activity_url=None):
        return None
    monkeypatch.setattr(td, "_report_activity", no_activity)
    dispatcher = ToolDispatcher(Settings())
    dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    async def no_auto_start(service_name, base_url):
        return False
    dispatcher._try_auto_start = no_auto_start
    dispatcher._retry_base_delay = 0.0
    return create_mcp_server(ToolRegistry(CONFIG), dispatcher, OutputSanitizer()), attempts


async def test_a_backend_that_never_answers_fails_once_after_the_cold_path_budget(monkeypatch):
    """f-5 v0.898: the one attempt already covers USS's whole cold path, so a ReadTimeout is not retried — otherwise a
    down backend holds the caller 3 x 141 + 1.5 s instead of 141 s."""
    def never(request):
        raise httpx.ReadTimeout("no answer within the read budget", request=request)
    server, attempts = _always(monkeypatch, never)
    async with Client(server) as client:
        result = await _call(client)
    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert (result.is_error, attempts) == (True, [Settings().USS_COLD_PATH_TIMEOUT_SECONDS]), (text, attempts)
    assert "timed out after 141" in text, text


@pytest.mark.parametrize("outcome", ["503", "connect"])
async def test_connect_errors_and_5xx_keep_their_retries(monkeypatch, outcome):
    def answer(request):
        if outcome == "connect":
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(503, text="not ready")
    server, attempts = _always(monkeypatch, answer)
    async with Client(server) as client:
        result = await _call(client)
    assert (result.is_error, len(attempts)) == (True, 3), attempts
