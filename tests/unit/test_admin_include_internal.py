"""The Admin MCP Service asks USS-RS for its internal view (user decision 2026-11-29, B1 (a) v0.275: the Admin MCP
returns the full internal shape inline — scores, rings, edge types, traverse routes, reasons, provenance).

USS-RS hides its internal fields unless the request says ``include_internal=true`` (BEH-11.11 step 6, ring route
first, the other search routes next). The visibility inventory (2026-12-01) found that no Admin tool could send it,
so the Admin view never received the hidden fields.

Contract: the Admin dispatcher sends ``include_internal=true`` as a QUERY parameter on every USS-RS request, GET and
POST alike. The ring route reads it from the query; the POST bodies stay untouched (the hybrid request is
``deny_unknown_fields``). Only USS-RS gets it — SAS, COS and audit-service have no such switch.

Admin-only: a dispatcher built without ``admin=True`` (anything that later becomes the Phase 2 Client-side service)
never sends it, and drops an ``include_internal`` a caller put in the payload.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = json.loads((ROOT / "tests" / "fixtures" / "uss_responses_oq95.json").read_text())
# AC-ETDI-1.0.495 (v0.366; strict since ETDI-1.0.2119): a USS-RS search body carries the two status words; the oq95
# recording predates them (USS-RS .2108/.2109).
FIXTURE["hybrid"] = {**FIXTURE["hybrid"], "execution_status": "complete", "retrieval_outcome": "results"}
FIXTURE["ring"] = {**FIXTURE["ring"], "execution_status": "complete", "retrieval_outcome": "results"}


def _settings():
    from src.core.config import Settings

    return Settings()


def _capture(dispatcher, body: dict | None = None) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=copy.deepcopy(body) if body is not None else {"results": [], "execution_status": "complete", "retrieval_outcome": "no_results"})

    dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return seen


@pytest.fixture(autouse=True)
def _no_lifecycle_calls(monkeypatch):
    """No activity report reaches the live HWC shim from these tests."""
    from src import tool_dispatcher

    monkeypatch.setattr(tool_dispatcher, "_report_activity", AsyncMock())


def _uss_tools(settings) -> list[str]:
    from src.tool_dispatcher import ToolDispatcher

    return sorted(n for n, r in ToolDispatcher(settings).routes.items() if r.base_url == settings.SEMANTIC_SEARCH_URL)


def _query(request: httpx.Request) -> dict[str, str]:
    return dict(request.url.params)


def _body(request: httpx.Request) -> dict:
    return json.loads(request.content) if request.content else {}


# ── The Admin dispatcher asks every USS-RS route for its internal view ─────────────────────────────────────────────


def test_every_uss_route_is_covered():
    """Guard: the parametrised set below is the USS-RS part of the live route table, ring and search routes included."""
    tools = _uss_tools(_settings())
    assert {"uss_ring_search", "hybrid_search", "semantic_search", "graph_traverse", "uss_hydrate"} <= set(tools)


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", _uss_tools(_settings()))
async def test_admin_dispatch_to_uss_sends_include_internal_true_in_the_query(tool):
    from src.tool_dispatcher import ToolDispatcher

    dispatcher = ToolDispatcher(_settings(), admin=True)
    seen = _capture(dispatcher)
    route = dispatcher.get_route(tool)
    payload = {"q": "oauth"} if route.method == "GET" else {"query": "oauth"}
    await dispatcher.dispatch(tool, payload)

    assert _query(seen[-1]).get("include_internal") == "true"
    assert "include_internal" not in _body(seen[-1]), "the POST body stays as the caller built it"


@pytest.mark.asyncio
async def test_admin_ring_search_keeps_its_own_query_parameters():
    from src.tool_dispatcher import ToolDispatcher

    dispatcher = ToolDispatcher(_settings(), admin=True)
    seen = _capture(dispatcher)
    await dispatcher.dispatch("uss_ring_search", {"q": "oauth", "scope": "books"})

    assert _query(seen[-1]) == {"q": "oauth", "scope": "books", "include_internal": "true"}


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["sa_build_call_graph", "code_analyze", "convert_pdf"])
async def test_admin_dispatch_to_other_backends_sends_nothing_extra(tool):
    """SAS, audit-service and COS have no include_internal switch: nothing is added to their requests."""
    from src.tool_dispatcher import ToolDispatcher

    dispatcher = ToolDispatcher(_settings(), admin=True)
    seen = _capture(dispatcher)
    await dispatcher.dispatch(tool, {"path": "/tmp/x"})

    assert "include_internal" not in _query(seen[-1])
    assert "include_internal" not in _body(seen[-1])


# ── Admin-only ────────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["uss_ring_search", "hybrid_search", "graph_operation"])
async def test_a_non_admin_dispatcher_never_asks_for_the_internal_view(tool):
    """The Phase 2 Client-side seed: built without admin=True, nothing asks for internal fields, and a caller's own
    include_internal is dropped from the query and the body."""
    from src.tool_dispatcher import ToolDispatcher

    dispatcher = ToolDispatcher(_settings())
    seen = _capture(dispatcher)
    route = dispatcher.get_route(tool)
    payload = {"q": "oauth", "include_internal": "true"} if route.method == "GET" else \
        {"query": "oauth", "include_internal": True}
    await dispatcher.dispatch(tool, payload)

    assert "include_internal" not in _query(seen[-1])
    assert "include_internal" not in _body(seen[-1])


def test_the_live_app_dispatcher_is_the_admin_one():
    """The MCP server and REST tools router mounted by src.main share one dispatcher: the Admin one."""
    import src.main as main

    assert main._dispatcher.admin is True


# ── End to end: an Admin MCP tool call returns the internal fields ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_admin_ring_search_tool_call_asks_for_and_returns_the_internal_fields():
    from src.security.output_sanitizer import OutputSanitizer
    from src.tool_dispatcher import ToolDispatcher
    from src.tools import uss_ring_search

    body = copy.deepcopy(FIXTURE["ring"])
    body["provenance_chains"] = [{"ring_level": 2, "edge_type": "SIMILAR_TO"}]   # what include_internal=true adds
    dispatcher = ToolDispatcher(_settings(), admin=True)
    seen = _capture(dispatcher, body)
    handler = uss_ring_search.create_handler(dispatcher, OutputSanitizer())

    out = await handler(q=FIXTURE["query"])

    assert _query(seen[-1]).get("include_internal") == "true"
    assert out["provenance_chains"] == body["provenance_chains"]
    assert "rings" in out
