"""ETDI-1.0.2716 RED (AC-ETDI-1.0.668, §9 OQ#118 (c), user 2026-12-08): the search tools reject Bloom input plus send no
tier boost.

WBS .2716: "Must fail unless hybrid_search, knowledge_search plus knowledge_refine reject bloom_tier_filter plus
bloom_tier_boost with the same named error, search_in, pattern_search, find_code_pattern plus diagram_search send no
tier_boost, plus the external contract's visible level drops bloom_tier_level"; AC-.668: "no gateway call sends
tier_boost; the visible level is granularity only" (trade-offs 118-5, 118-6, 118-7; caller audit .2727).

- over MCP and REST, each of the three tools called with either control (any value, null included) fails with the one
  named error ask uses for difficulty (``unsupported_capability``, 400 on REST, not retryable, the same words), with no
  dispatch; their input models refuse it with the same error rather than ignoring it, and no longer have the fields;
- none of the three offers a Bloom control in its MCP schema or its listed description;
- no search tool's dispatched payload carries ``tier_boost`` or ``bloom_tier_filter``;
- the dormant external contract's visible level is ``granularity`` only: ``bloom_tier_level`` is not kept.
"""

from __future__ import annotations

import copy
import importlib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[3]
TOOLS = ["hybrid_search", "knowledge_search", "knowledge_refine"]
CONTROLS = {"bloom_tier_filter": [2, 3], "bloom_tier_boost": True}
CASES = [(tool, param, value) for tool in TOOLS for param, value in
         [("bloom_tier_filter", [2, 3]), ("bloom_tier_filter", None), ("bloom_tier_boost", True),
          ("bloom_tier_boost", False)]]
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


def _named_text(param: str) -> str:
    from src.security.tool_errors import unsupported_capability_text

    return unsupported_capability_text(param)


# ── rejected by name, the same way as ask's difficulty ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("tool,param,value", CASES)
async def test_an_mcp_call_carrying_a_bloom_control_fails_with_the_named_error_and_nothing_is_sent(tool, param, value):
    from fastmcp import Client

    dispatcher = _dispatcher()
    async with Client(_server(dispatcher)) as client:
        result = await client.call_tool(tool, {"query": "dependency injection", param: value}, raise_on_error=False)
    text = " ".join(getattr(c, "text", "") for c in result.content)

    assert result.is_error, text
    assert text == _named_text(param), text
    dispatcher.dispatch.assert_not_awaited()


@pytest.mark.parametrize("admin", [True, False], ids=["admin", "non-admin"])
@pytest.mark.parametrize("tool,param,value", CASES)
def test_a_rest_call_carrying_a_bloom_control_is_a_400_with_the_named_error_and_no_dispatch(tool, param, value, admin):
    client, dispatcher = _rest(admin)

    resp = client.post(f"/api/v1/tools/{tool}", json={"query": "dependency injection", param: value})

    assert resp.status_code == 400, resp.text
    assert resp.json() == {"error": "unsupported_capability", "parameter": param, "retryable": False,
                           "message": _named_text(param)}, resp.text
    dispatcher.dispatch.assert_not_awaited()


def _models():
    from src.models.schemas import HybridSearchInput, KnowledgeRefineInput, KnowledgeSearchInput

    return {"hybrid_search": HybridSearchInput, "knowledge_search": KnowledgeSearchInput,
            "knowledge_refine": KnowledgeRefineInput}


@pytest.mark.parametrize("tool,param,value", CASES)
def test_the_input_model_refuses_it_with_the_named_error_never_ignoring_it(tool, param, value):
    from src.core.errors import UnsupportedCapabilityError

    with pytest.raises(UnsupportedCapabilityError) as caught:
        _models()[tool](query="dependency injection", **{param: value})
    assert (caught.value.parameter, caught.value.code, caught.value.http_status, caught.value.retryable) == (
        param, "unsupported_capability", 400, False)
    assert str(caught.value) == _named_text(param)


@pytest.mark.parametrize("tool", TOOLS)
def test_the_input_model_has_no_bloom_field(tool):
    model = _models()[tool]
    for param in CONTROLS:
        assert param not in model.model_fields, (tool, param)
        assert param not in model.model_json_schema()["properties"], (tool, param)


# ── no Bloom control on offer ─────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_no_mcp_schema_nor_listed_description_offers_a_bloom_control():
    from fastmcp import Client

    async with Client(_server(_dispatcher())) as client:
        tools = {t.name: t for t in await client.list_tools()}
    for tool in TOOLS:
        assert not {p for p in tools[tool].inputSchema.get("properties", {}) if "bloom" in p}, tool
        assert "bloom" not in (tools[tool].description or "").lower(), (tool, tools[tool].description)


@pytest.mark.parametrize("tool", TOOLS)
def test_no_handler_docstring_offers_a_bloom_control(tool):
    import inspect

    from src.security.output_sanitizer import OutputSanitizer

    handler = importlib.import_module(f"src.tools.{tool}").create_handler(_dispatcher(), OutputSanitizer())
    assert "bloom" not in (inspect.getdoc(handler) or "").lower(), tool


# ── no search tool sends tier_boost (nor a Bloom filter) ──────────────────────────────────────────────────────────

SEARCH_CALLS = [
    ("ask", {"query": "fencing tokens"}),
    ("hybrid_search", {"query": "fencing tokens"}),
    ("knowledge_search", {"query": "fencing tokens"}),
    ("knowledge_refine", {"query": "fencing tokens"}),
    ("search_in", {"query": "fencing tokens", "source": "textbooks"}),
    ("search_in", {"query": "retry with backoff", "source": "code"}),
    ("search_in", {"query": "circuit breaker", "source": "patterns"}),
    ("search_in", {"query": "event sourcing", "source": "diagrams"}),
    ("pattern_search", {"query": "circuit breaker"}),
    ("pattern_search", {"query": "god class", "pattern_type": "bad"}),
    ("find_code_pattern", {"query": "retry with backoff"}),
    ("find_code_pattern", {"query": "retry with backoff", "examples": "good"}),
    ("diagram_search", {"query": "event sourcing"}),
    ("semantic_search", {"query": "fencing tokens"}),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("tool,args", SEARCH_CALLS, ids=[f"{t}-{i}" for i, (t, _) in enumerate(SEARCH_CALLS)])
async def test_no_search_tool_sends_tier_boost_or_a_bloom_filter(tool, args):
    dispatcher = _dispatcher()
    handler = importlib.import_module(f"src.tools.{tool}").create_handler(dispatcher, MagicMock(sanitize=lambda b: b))

    await handler(**copy.deepcopy(args))

    assert dispatcher.dispatch.await_args_list, f"{tool} dispatched nothing"
    for call in dispatcher.dispatch.await_args_list:
        sent = call.args[1]
        assert "tier_boost" not in sent, f"{tool} still sends tier_boost: {sent}"
        assert "bloom_tier_filter" not in sent, f"{tool} still sends bloom_tier_filter: {sent}"


# ── the visible level is granularity only ─────────────────────────────────────────────────────────────────────────


def test_the_external_contract_keeps_no_bloom_tier_level():
    from src.security.external_contract import ALLOWED_KEYS, HYBRID_VISIBLE_KEYS

    assert "bloom_tier_level" not in HYBRID_VISIBLE_KEYS
    assert "bloom_tier_level" not in ALLOWED_KEYS
    assert "granularity" in HYBRID_VISIBLE_KEYS


def test_a_projected_hit_carries_its_granularity_and_no_bloom_tier_level():
    from src.security.external_contract import project

    body = {"results": [{"id": "ch-1", "score": 0.9, "bloom_tier_level": 3,
                         "payload": {"granularity": "chapter", "bloom_tier_level": 3, "content": "leases"}}],
            "total": 1}
    out = project(copy.deepcopy(body), collection="chapters")

    item = out["results"][0]
    assert item["granularity"] == "chapter"
    assert "bloom_tier_level" not in item
