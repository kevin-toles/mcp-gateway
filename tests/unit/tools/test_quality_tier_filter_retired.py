"""ETDI-1.0.2365 RED (AC-ETDI-1.0.532, §9 OQ#119 closed by triage, v0.470): mcp-gateway knowledge_refine plus
hybrid_search no longer offer or forward quality_tier_filter.

Verification (AC-.532): neither tool's input schema nor signature names quality_tier_filter; a call carrying it is a
validation error naming the parameter, never silently dropped; no payload sent to USS-RS carries it.

Must fail if knowledge_refine or hybrid_search names quality_tier_filter in its schema or signature, silently drops a
call carrying it, or forwards it to USS-RS. Mutation check: restoring the field turns it red.

Restates the WBS-TXS5 tests in test_hybrid_search_tier.py that pinned the field (schema, forwarding, the 1-3 range).
"""

from __future__ import annotations

import inspect
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[3]
TOOLS = ["hybrid_search", "knowledge_refine"]
FIELD = "quality_tier_filter"


@pytest.fixture(autouse=True)
def audit_path(tmp_path, monkeypatch):
    """No test writes the live logs/audit.jsonl."""
    from src.security import tool_errors

    path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(path))
    return path


def _models():
    from src.models.schemas import HybridSearchInput, KnowledgeRefineInput

    return {"hybrid_search": HybridSearchInput, "knowledge_refine": KnowledgeRefineInput}


def _dispatcher():
    dispatcher = MagicMock()
    result = MagicMock(status_code=200, body={"results": [], "total": 0, "execution_status": "complete",
                                              "retrieval_outcome": "no_results"})
    dispatcher.dispatch = AsyncMock(return_value=result)
    return dispatcher


def _handler(tool, dispatcher):
    import importlib

    from src.security.output_sanitizer import OutputSanitizer

    return importlib.import_module(f"src.tools.{tool}").create_handler(dispatcher, OutputSanitizer())


# ── not offered ───────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("tool", TOOLS)
def test_the_input_model_has_no_such_field(tool):
    model = _models()[tool]
    assert FIELD not in model.model_fields
    assert FIELD not in model.model_json_schema()["properties"]


@pytest.mark.parametrize("tool", TOOLS)
def test_the_handler_signature_and_docstring_name_no_such_parameter(tool):
    handler = _handler(tool, _dispatcher())
    assert FIELD not in inspect.signature(handler).parameters
    assert FIELD not in (inspect.getdoc(handler) or "")


@pytest.mark.asyncio
async def test_neither_mcp_tool_schema_names_it():
    from fastmcp import Client

    from src.security.output_sanitizer import OutputSanitizer
    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    server = create_mcp_server(ToolRegistry(ROOT / "config" / "tools.yaml"), _dispatcher(), OutputSanitizer())
    async with Client(server) as client:
        tools = {t.name: t for t in await client.list_tools()}
    for tool in TOOLS:
        assert FIELD not in tools[tool].inputSchema.get("properties", {}), tool
        assert FIELD not in (tools[tool].description or ""), tool


# ── a call carrying it is refused, naming it, and nothing is sent ─────────────────────────────────────────────────


@pytest.mark.parametrize("tool", TOOLS)
def test_the_input_model_refuses_it_naming_the_parameter(tool):
    with pytest.raises(ValidationError) as caught:
        _models()[tool](query="dependency injection", **{FIELD: [1]})
    assert FIELD in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", TOOLS)
async def test_an_mcp_call_carrying_it_is_a_validation_error_naming_it_and_nothing_is_sent(tool):
    from fastmcp import Client

    from src.security.output_sanitizer import OutputSanitizer
    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    dispatcher = _dispatcher()
    server = create_mcp_server(ToolRegistry(ROOT / "config" / "tools.yaml"), dispatcher, OutputSanitizer())
    async with Client(server) as client:
        result = await client.call_tool(tool, {"query": "dependency injection", FIELD: [1]}, raise_on_error=False)
    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert result.is_error and FIELD in text, text
    dispatcher.dispatch.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", TOOLS)
async def test_a_direct_handler_call_carrying_it_is_refused_and_nothing_is_sent(tool):
    dispatcher = _dispatcher()
    with pytest.raises(TypeError) as caught:
        await _handler(tool, dispatcher)(query="dependency injection", **{FIELD: [1]})
    assert FIELD in str(caught.value)
    dispatcher.dispatch.assert_not_awaited()


# ── no payload to USS-RS carries it; the Bloom filter still goes ──────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", TOOLS)
async def test_no_payload_carries_it_and_the_bloom_filter_still_goes(tool):
    dispatcher = _dispatcher()
    await _handler(tool, dispatcher)(query="dependency injection", bloom_tier_filter=[2, 3])
    payload = dispatcher.dispatch.await_args.args[1]
    assert FIELD not in payload
    assert payload["bloom_tier_filter"] == [2, 3]
