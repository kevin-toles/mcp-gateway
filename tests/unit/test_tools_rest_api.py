"""ETDI-1.0.1764 (AC-ETDI-1.0.443): the REST tools route keeps the external contract.

`POST /api/v1/tools/{name}` forwarded the caller's arguments to USS-RS untouched and returned USS-RS's raw error text.
Live 2026-11-29 (A1 report): `semantic_search` with `top_k` came back as a 422 whose detail named the field plus USS-RS's
whole HybridSearchRequest field list. For the 15 external tools the route now runs the tool's own handler, the same as MCP
(validation, argument mapping, ExternalContract outbound plus projection, coarse errors). A bad argument is a coarse
`invalid_request` that names no field; a ring search comes back as the flat external list.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.config import Settings
from src.tool_dispatcher import ToolDispatcher
from src.tools_rest_api import create_tools_router

FIXTURE = json.loads((Path(__file__).parents[1] / "fixtures" / "uss_responses_oq95.json").read_text())
# AC-ETDI-1.0.495 (v0.366; strict since ETDI-1.0.2119): a USS-RS search body carries the two status words; the oq95
# recording predates them (USS-RS .2108/.2109).
FIXTURE["hybrid"] = {**FIXTURE["hybrid"], "execution_status": "complete", "retrieval_outcome": "results"}
FIXTURE["ring"] = {**FIXTURE["ring"], "execution_status": "complete", "retrieval_outcome": "results"}
FORBIDDEN = {"score", "rank", "rings", "ring_0", "ring_level", "edge_type", "path_types", "provenance_chains",
             "training_signal", "reason", "relevance", "vector_score", "graph_score", "chapter_id", "book_title"}
# step 8 forbids the `suggested_searches` reason and relevance, not the suggestions themselves


def _client(body: dict, status: int = 200):
    dispatcher = ToolDispatcher(Settings())
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(body=copy.deepcopy(body), status_code=status, elapsed_ms=1.0))
    app = FastAPI()
    app.include_router(create_tools_router(dispatcher))
    return TestClient(app, raise_server_exceptions=False), dispatcher


def _keys(v, acc):
    if isinstance(v, dict):
        for k, x in v.items():
            acc.add(k)
            _keys(x, acc)
    elif isinstance(v, list):
        for x in v:
            _keys(x, acc)
    return acc


@pytest.mark.parametrize("args", [{"query": "fencing tokens", "top_k": "many"}, {"query": "fencing tokens", "top_k": -5},
                                  {"query": "fencing tokens", "bogus": 1}], ids=["not_an_int", "below_one", "unknown"])
def test_a_rest_call_with_a_bad_argument_gets_a_coarse_invalid_request_naming_no_field(args):
    client, dispatcher = _client(FIXTURE["hybrid"])
    resp = client.post("/api/v1/tools/semantic_search", json=args)
    assert resp.status_code == 400, resp.text
    assert resp.json() == {"error": "invalid_request"}
    dispatcher.dispatch.assert_not_awaited()


# v0.706 correction (AC-ETDI-1.0.715, orchestrator 2026-12-10): coarse words are the dormant external contract's only;
# the Admin path fails with the internal detail, the audit keeps the coarse code.
def test_a_uss_rs_error_on_the_rest_route_answers_its_status_plus_body():
    real_422 = {"error": "backend returned HTTP 422", "detail": "Failed to deserialize the JSON body into the target type: "
                "top_k: unknown field `top_k`, expected one of `q`, `query`, `embedding`"}
    client, _ = _client(real_422, status=422)
    resp = client.post("/api/v1/tools/semantic_search", json={"query": "fencing tokens"})
    assert resp.status_code == 422, resp.text
    assert resp.json() == {"tool": "semantic_search", "status_code": 422, "body": real_422}, resp.text


@pytest.mark.skip(reason="Phase 2 Client-side service: the external contract is dormant in the Admin MCP Service (ETDI v0.275, user decision B1 (a), 2026-11-30)")
def test_a_rest_ring_search_returns_the_flat_external_shape():
    client, dispatcher = _client(FIXTURE["ring"])
    resp = client.post("/api/v1/tools/uss_ring_search", json={"q": FIXTURE["query"]})
    assert resp.status_code == 200, resp.text
    body = resp.json()["body"]
    assert isinstance(body["results"], list) and body["results"]
    assert not _keys(body, set()) & FORBIDDEN, sorted(_keys(body, set()) & FORBIDDEN)
    sent = dispatcher.dispatch.await_args
    assert "include_internal" not in json.dumps(sent.args[1:] + tuple(sent.kwargs.values()), default=str)


def test_a_rest_semantic_search_maps_its_arguments_like_mcp():
    client, dispatcher = _client(FIXTURE["hybrid"])
    resp = client.post("/api/v1/tools/semantic_search", json={"query": "fencing tokens", "top_k": 3})
    assert resp.status_code == 200, resp.text
    payload = dispatcher.dispatch.await_args.args[1]
    assert payload["limit"] == 3 and "top_k" not in payload and "min_score" not in payload


# ETDI-1.0.1776 (AC-ETDI-1.0.447, v0.263): the REST tool listing names no backend — no `backend_url`, no host, port or
# route path in any entry (the v0.256 bug class: the external surface names no implementation detail).
def test_the_rest_tool_listing_names_no_backend_host_port_or_route():
    import re

    client, _ = _client({})
    resp = client.get("/api/v1/tools/")
    assert resp.status_code == 200, resp.text
    tools = resp.json()["tools"]
    assert tools and all("backend_url" not in t for t in tools), tools[:2]
    leak = re.compile(r"https?://|localhost|127\.0\.0\.1|:\d{2,5}\b|/v1/|/api/")
    named = [t for t in tools if any(leak.search(str(v)) for v in t.values())]
    assert not named, named[:3]


# ETDI-1.0.1790 (AC-ETDI-1.0.452, v0.267): an unknown REST tool is a coarse not_found naming no tool. Live 2026-11-29
# (notes live-verify-446b686-2026-11-29): POST /api/v1/tools/ask → 404 "Tool 'ask' not found. Available: <every tool>".
# ask and search_in were the live example; since v0.268 they are reachable (.1794, below), so the unknown names here are
# made up.
@pytest.mark.parametrize("name", ["no_such_tool_for_rest_test", "graph_query_typo"])
def test_an_unknown_rest_tool_is_a_coarse_not_found_naming_no_tool(name):
    client, dispatcher = _client({})
    resp = client.post(f"/api/v1/tools/{name}", json={"query": "fencing tokens"})
    assert resp.status_code == 404, resp.text
    assert resp.json() == {"error": "not_found"}, resp.text
    for tool in ("semantic_search", "graph_query", "Available", name):
        assert tool not in resp.text, f"{tool!r} in {resp.text!r}"
    dispatcher.dispatch.assert_not_awaited()


# ETDI-1.0.1794 (AC-ETDI-1.0.452 widened, v0.268): every external tool is reachable over REST through its own handler —
# ask and search_in included. They have no dispatcher route of their own (they dispatch as hybrid_search /
# knowledge_refine), so the route lookup came first and refused them.
@pytest.mark.parametrize(("name", "dispatched_as"), [("ask", "hybrid_search"), ("search_in", "knowledge_refine")])
def test_ask_and_search_in_reach_their_own_handlers_over_rest(name, dispatched_as):
    client, dispatcher = _client(FIXTURE["hybrid"])
    resp = client.post(f"/api/v1/tools/{name}", json={"query": "fencing tokens to prevent split brain"})
    assert resp.status_code == 200, resp.text
    assert isinstance(resp.json()["body"]["results"], list)
    assert dispatcher.dispatch.await_args.args[0] == dispatched_as


# ETDI-1.0.1796 (AC-ETDI-1.0.452 reopened, v0.269): the opt-in diagnostics preflight runs for external tools again; its
# failure is a coarse 503 {"error": "unavailable"} naming nothing, and the preflight's own text (which names the
# service) goes only to the audit log's error_detail.
def test_a_failing_preflight_on_an_external_tool_is_a_coarse_unavailable(monkeypatch):
    import src.preflight
    from src.security import external_contract, tool_errors

    async def failing(tool_name, settings):
        raise RuntimeError("Dependency service 'semantic-search' is not running (connection failed)")

    monkeypatch.setattr(src.preflight, "preflight_check", failing)
    # the wake step runs first (below): point it at a cold port and a fake shim that cannot wake it, never the live ones
    import src.tool_dispatcher

    backend_port = _free_port()
    shim, _, _ = _fake_lifecycle(backend_port, wakes=False)
    monkeypatch.setenv("MCP_GATEWAY_UNIFIED_SEARCH_RS_URL", f"http://127.0.0.1:{backend_port}")
    monkeypatch.setenv("MCP_GATEWAY_LIFECYCLE_ACTIVITY_URL", f"http://127.0.0.1:{shim.server_address[1]}/activity/")
    client, dispatcher = _client(FIXTURE["hybrid"])
    try:
        resp = client.post("/api/v1/tools/semantic_search?diagnostics=true", json={"query": "fencing tokens"})
    finally:
        shim.shutdown()
    assert resp.status_code == 503 and resp.json() == {"error": "unavailable"}, resp.text
    assert "semantic-search" not in resp.text and "Dependency" not in resp.text
    dispatcher.dispatch.assert_not_awaited()
    entries = [json.loads(line) for line in Path(tool_errors._audit_log_path()).read_text().splitlines()]
    [entry] = [e for e in entries if e["tool"] == "semantic_search"]
    assert entry["error_code"] == "unavailable" and "semantic-search" in entry["error_detail"], entry


def test_without_diagnostics_an_external_tool_runs_no_preflight(monkeypatch):
    import src.preflight

    called = []

    async def spy(tool_name, settings):
        called.append(tool_name)

    monkeypatch.setattr(src.preflight, "preflight_check", spy)
    client, dispatcher = _client(FIXTURE["hybrid"])
    assert client.post("/api/v1/tools/semantic_search", json={"query": "fencing tokens"}).status_code == 200
    assert called == [] and dispatcher.dispatch.await_count == 1


# ── A diagnostics call wakes a cold backend before it judges it (lifecycle bug, orchestrator 2026-11-29) ─────────────
# Valid requests drive service lifecycle, never a health check refusing first. preflight_check only GETs /health, so
# with ?diagnostics=true a cold backend got 503 before dispatch's HWC wake (_try_auto_start → POST
# :8079/activity/{svc}?wait=true) could run. Now: wake through that same path, then preflight; only a backend still
# unhealthy after the wake is 503. Fakes only — a fake HWC shim plus a fake backend on free ports, never the live shim.

import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Health(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path.startswith("/health") else 404)
        self.end_headers()

    def log_message(self, *args):
        pass


def _fake_lifecycle(backend_port: int, wakes: bool):
    """A fake HWC shim: POST /activity/<svc> starts the fake backend (when `wakes`) and answers 200, else 503."""
    started, posts = [], []

    class _Shim(BaseHTTPRequestHandler):
        def do_POST(self):
            posts.append(self.path)
            if wakes and not started:
                backend = ThreadingHTTPServer(("127.0.0.1", backend_port), _Health)
                threading.Thread(target=backend.serve_forever, daemon=True).start()
                started.append(backend)
            self.send_response(200 if wakes else 503)
            self.end_headers()

        def log_message(self, *args):
            pass

    shim = ThreadingHTTPServer(("127.0.0.1", _free_port()), _Shim)
    threading.Thread(target=shim.serve_forever, daemon=True).start()
    return shim, started, posts


@pytest.mark.parametrize(("tool", "args"), [("semantic_search", {"query": "fencing tokens"}),
                                            ("graph_operation", {"operation": "schema_summary", "params": {}})],
                         ids=["external", "routed"])
def test_a_diagnostics_call_wakes_a_cold_backend_then_serves(tool, args, monkeypatch):
    import src.tool_dispatcher

    backend_port = _free_port()   # nothing listening: the backend is cold
    shim, started, posts = _fake_lifecycle(backend_port, wakes=True)
    monkeypatch.setenv("MCP_GATEWAY_UNIFIED_SEARCH_RS_URL", f"http://127.0.0.1:{backend_port}")
    monkeypatch.setenv("MCP_GATEWAY_LIFECYCLE_ACTIVITY_URL", f"http://127.0.0.1:{shim.server_address[1]}/activity/")
    try:
        client, dispatcher = _client(FIXTURE["hybrid"])
        resp = client.post(f"/api/v1/tools/{tool}?diagnostics=true", json=args)
        assert resp.status_code == 200, resp.text
        assert posts and posts[0].startswith("/activity/semantic-search") and started, posts
        assert dispatcher.dispatch.await_count == 1
    finally:
        shim.shutdown()
        for s in started:
            s.shutdown()


def test_a_backend_still_unhealthy_after_the_wake_is_a_coarse_unavailable(monkeypatch):
    import src.tool_dispatcher

    backend_port = _free_port()
    shim, _, posts = _fake_lifecycle(backend_port, wakes=False)
    monkeypatch.setenv("MCP_GATEWAY_UNIFIED_SEARCH_RS_URL", f"http://127.0.0.1:{backend_port}")
    monkeypatch.setenv("MCP_GATEWAY_LIFECYCLE_ACTIVITY_URL", f"http://127.0.0.1:{shim.server_address[1]}/activity/")
    try:
        client, dispatcher = _client(FIXTURE["hybrid"])
        resp = client.post("/api/v1/tools/semantic_search?diagnostics=true", json={"query": "fencing tokens"})
        assert resp.status_code == 503 and resp.json() == {"error": "unavailable"}, resp.text
        assert posts, "the wake was attempted first"
        dispatcher.dispatch.assert_not_awaited()
    finally:
        shim.shutdown()


# ETDI-1.0.1839 (AC-ETDI-1.0.465, v0.285): the REST route uses each route's declared HTTP method, and the wrapper answers
# with the backend's error status. Live 2026-11-30 (notes live-verify-3129088-2026-11-30): REST cms_get_metrics → CMS
# 405 "Method Not Allowed" (CMS serves GET /v1/context/metrics) inside a 200 wrapper. A mock transport is the backend,
# so the method the gateway really sends is seen.
import httpx as _httpx


def _real_dispatch_client(backend):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.core.config import Settings
    from src.tool_dispatcher import ToolDispatcher

    dispatcher = ToolDispatcher(Settings())
    dispatcher._client = _httpx.AsyncClient(transport=_httpx.MockTransport(backend))
    app = FastAPI()
    app.include_router(create_tools_router(dispatcher))
    return TestClient(app, raise_server_exceptions=False)


def test_a_get_routed_tool_reaches_its_backend_by_get_over_rest():
    seen = []

    def cms(request):
        seen.append((request.method, request.url.path))
        if request.method != "GET":
            return _httpx.Response(405, json={"detail": "Method Not Allowed"})
        return _httpx.Response(200, json={"segments": 0})

    resp = _real_dispatch_client(cms).post("/api/v1/tools/cms_get_metrics", json={"conversation_id": ""})
    assert seen == [("GET", "/v1/context/metrics")], seen
    assert resp.status_code == 200 and resp.json()["body"] == {"segments": 0}, resp.text


def test_a_backend_405_comes_back_as_an_error_not_a_200_wrapper():
    def refuses(request):
        return _httpx.Response(405, json={"detail": "Method Not Allowed"})

    resp = _real_dispatch_client(refuses).post("/api/v1/tools/cms_get_metrics", json={"conversation_id": ""})
    assert resp.status_code == 405, resp.text
