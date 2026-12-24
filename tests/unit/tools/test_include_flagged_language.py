"""ETDI-1.0.2556 RED (AC-ETDI-1.0.619, §9 OQ#79 f-S, v0.587/v0.588 names): the MCP opt-in for flagged-language content.

AC-.619: "mcp-gateway's search tools declare `include_flagged_language` (bool, default false) plus forward it unchanged
to USS-RS plus the Python USS". Black-box: "each search tool's schema lists the opt-in, omitted means flagged content
stays hidden, set means it is forwarded". USS-RS honours it on /v1/search/hybrid and /v1/search/rings (AC-.617, live
81bc469); the gateway's 10 search tools reach those two routes (SEMANTIC_SEARCH_URL is USS-RS :8081). Omitted, nothing
is sent, so USS-RS's default (false) keeps flagged content hidden; set, the tool sends it. No live port: the dispatcher
is a mock.
"""

from __future__ import annotations

import copy
import importlib
import inspect
from unittest.mock import AsyncMock, MagicMock

import pytest

SEARCH_CALLS = [
    ("ask", {"query": "fencing tokens"}),
    ("search_in", {"query": "fencing tokens"}),
    ("semantic_search", {"query": "fencing tokens"}),
    ("hybrid_search", {"query": "fencing tokens"}),
    ("knowledge_search", {"query": "fencing tokens"}),
    ("knowledge_refine", {"query": "fencing tokens"}),
    ("find_code_pattern", {"query": "retry with backoff"}),
    ("pattern_search", {"query": "circuit breaker"}),
    ("diagram_search", {"query": "event sourcing"}),
    ("uss_ring_search", {"q": "fencing tokens"}),
]
BODY = {"results": [{"id": "ch-1", "score": 0.9, "payload": {"chapter_title": "Leases"}}], "total": 1,
        "execution_status": "complete", "retrieval_outcome": "results"}


@pytest.fixture(autouse=True)
def audit_path(tmp_path, monkeypatch):
    from src.security import tool_errors

    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(tmp_path / "audit.jsonl"))


def _handler(tool: str):
    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(body=copy.deepcopy(BODY), status_code=200, elapsed_ms=1.0))
    return importlib.import_module(f"src.tools.{tool}").create_handler(dispatcher, MagicMock(sanitize=lambda b: b)), \
        dispatcher


def _sent(dispatcher) -> dict:
    return dispatcher.dispatch.await_args.args[1]


@pytest.mark.parametrize("tool,args", SEARCH_CALLS)
def test_every_search_tool_declares_the_opt_in_default_false(tool, args):
    handler, _ = _handler(tool)
    params = inspect.signature(handler).parameters
    assert "include_flagged_language" in params, f"{tool} does not declare include_flagged_language"
    assert params["include_flagged_language"].default is False
    assert params["include_flagged_language"].annotation in (bool, "bool")


@pytest.mark.asyncio
@pytest.mark.parametrize("tool,args", SEARCH_CALLS)
async def test_omitted_sends_nothing_so_flagged_content_stays_hidden(tool, args):
    handler, dispatcher = _handler(tool)
    await handler(**args)
    assert _sent(dispatcher).get("include_flagged_language") in (None, False, "false")


@pytest.mark.asyncio
@pytest.mark.parametrize("tool,args", SEARCH_CALLS)
async def test_set_is_forwarded_to_the_backend(tool, args):
    handler, dispatcher = _handler(tool)
    assert "include_flagged_language" in inspect.signature(handler).parameters, f"{tool} has no opt-in to set"
    await handler(**args, include_flagged_language=True)
    assert _sent(dispatcher).get("include_flagged_language") in (True, "true")


def test_the_mcp_schemas_list_the_opt_in():
    from pathlib import Path

    from src.server import create_mcp_server
    from src.security.output_sanitizer import OutputSanitizer
    from src.tool_registry import ToolRegistry

    import asyncio

    mcp = create_mcp_server(ToolRegistry(Path(__file__).parents[3] / "config" / "tools.yaml"), MagicMock(),
                            OutputSanitizer())
    tools = asyncio.run(mcp.list_tools())
    missing = []
    for tool, _ in SEARCH_CALLS:
        found = tools.get(tool) if isinstance(tools, dict) else next((t for t in tools if t.name == tool), None)
        assert found is not None, f"{tool} is not registered"
        schema = getattr(found, "parameters", None) or {}
        if "include_flagged_language" not in schema.get("properties", {}):
            missing.append(tool)
    assert missing == []
