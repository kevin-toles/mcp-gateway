"""ETDI-1.0.2389 RED (AC-ETDI-1.0.543, v0.479): the mcp-gateway uss_ring_search tool drops its `collection` argument —
it was forwarded to the rings route, which never read it; `scope` stays the corpus selector.

Verification (AC-.543): the tool has no collection argument plus never sends one; scope, include_code_chunks plus
include_diagrams are forwarded as before.

Must fail if the tool takes or forwards `collection`; scope plus the include flags are forwarded as before.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from src.core.config import Settings
from src.security.output_sanitizer import OutputSanitizer
from src.tool_dispatcher import ToolDispatcher

ROOT = Path(__file__).resolve().parents[3]
RING = {"ring_0": {"id": "c1", "score": 0.9}, "rings": {}, "execution_status": "complete",
        "retrieval_outcome": "results"}


@pytest.fixture(autouse=True)
def audit_path(tmp_path, monkeypatch):
    """No test writes the live logs/audit.jsonl."""
    from src.security import tool_errors

    path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(path))
    return path


@pytest.fixture
def sent():
    return []


@pytest.fixture
def dispatcher(sent):
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=RING)

    d = ToolDispatcher(Settings())
    d._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return d


def _handler(dispatcher):
    from src.tools.uss_ring_search import create_handler

    return create_handler(dispatcher, OutputSanitizer())


# ── no collection argument ────────────────────────────────────────────────────────────────────────────────────────


def test_the_handler_takes_no_collection(dispatcher):
    handler = _handler(dispatcher)
    assert "collection" not in inspect.signature(handler).parameters
    assert "collection" not in (inspect.getdoc(handler) or "").lower().split("args:")[-1]


def test_the_input_model_has_no_collection_and_refuses_one():
    from src.models.schemas import USSRingSearchInput

    assert "collection" not in USSRingSearchInput.model_fields
    with pytest.raises(ValidationError) as caught:
        USSRingSearchInput(q="fencing tokens", collection="chapters")
    assert "collection" in str(caught.value)


@pytest.mark.asyncio
async def test_the_mcp_schema_names_no_collection_and_a_call_carrying_one_is_refused(dispatcher, sent):
    from fastmcp import Client

    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    server = create_mcp_server(ToolRegistry(ROOT / "config" / "tools.yaml"), dispatcher, OutputSanitizer())
    async with Client(server) as client:
        [ring] = [t for t in await client.list_tools() if t.name == "uss_ring_search"]
        result = await client.call_tool("uss_ring_search", {"q": "fencing tokens", "collection": "chapters"},
                                        raise_on_error=False)
    assert "collection" not in ring.inputSchema.get("properties", {})
    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert result.is_error and "collection" in text, text
    assert sent == [], "nothing reaches the rings route"


@pytest.mark.asyncio
async def test_a_direct_call_carrying_collection_is_refused_and_nothing_is_sent(dispatcher, sent):
    with pytest.raises(TypeError) as caught:
        await _handler(dispatcher)(q="fencing tokens", collection="chapters")
    assert "collection" in str(caught.value)
    assert sent == []


# ── never sends one; scope and the include flags as before ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_never_sends_collection_and_forwards_scope_and_the_include_flags(dispatcher, sent):
    await _handler(dispatcher)(q="fencing tokens", scope="theory", include_code_chunks=True, include_diagrams=True)

    [request] = sent
    assert (request.method, request.url.path) == ("GET", "/v1/search/rings")
    params = dict(request.url.params)
    assert "collection" not in params
    assert params == {"q": "fencing tokens", "scope": "theory", "include_code_chunks": "true",
                      "include_diagrams": "true"}


@pytest.mark.asyncio
async def test_defaults_send_only_the_query(dispatcher, sent):
    await _handler(dispatcher)(q="fencing tokens")
    assert dict(sent[0].url.params) == {"q": "fencing tokens"}
