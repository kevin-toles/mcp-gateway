"""uss_embed reaches USS-RS POST /v1/embed with the text as ``?q=`` (OQ#122 writeup, side effect: "the Admin MCP tool
uss_embed"). USS-RS's embed handler reads only the query string (``routes/embed.rs:84-91``: ``Query<EmbedParams>``,
``q`` required and non-empty); the gateway sent ``{"text": …}`` as a JSON body, so every call answered 400
``missing_query``.

The tool's public argument stays ``text``. The mapping lives on the dispatcher route, so the MCP tool and the REST
tools route (which dispatches ``uss_embed`` straight to the route with the caller's payload) both send ``q``.
"""

from __future__ import annotations

import inspect
import json
from unittest.mock import AsyncMock

import httpx
import pytest

TEXT = "fencing tokens & leases / naïve?"


def _settings():
    from src.core.config import Settings

    return Settings()


def _capture(dispatcher) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"embedding": [0.1, 0.2], "dimensions": 2})

    dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return seen


@pytest.fixture(autouse=True)
def _no_lifecycle_calls(monkeypatch):
    from src import tool_dispatcher

    monkeypatch.setattr(tool_dispatcher, "_report_activity", AsyncMock())


def _sent_body(request: httpx.Request) -> dict:
    return json.loads(request.content) if request.content else {}


@pytest.mark.asyncio
@pytest.mark.parametrize("admin", [False, True])
async def test_dispatching_uss_embed_sends_the_text_as_the_q_query_parameter(admin):
    from src.tool_dispatcher import ToolDispatcher

    dispatcher = ToolDispatcher(_settings(), admin=admin)
    seen = _capture(dispatcher)

    await dispatcher.dispatch("uss_embed", {"text": TEXT})

    request = seen[-1]
    assert request.method == "POST"
    assert request.url.path == "/v1/embed"
    assert request.url.params.get("q") == TEXT, "USS-RS reads only ?q="
    assert "text" not in request.url.params
    assert "text" not in _sent_body(request) and "q" not in _sent_body(request), "the text is not sent twice"


@pytest.mark.asyncio
async def test_the_q_value_is_url_encoded():
    from src.tool_dispatcher import ToolDispatcher

    dispatcher = ToolDispatcher(_settings())
    seen = _capture(dispatcher)

    await dispatcher.dispatch("uss_embed", {"text": TEXT})

    raw = seen[-1].url.query.decode()
    assert "q=" in raw
    assert " " not in raw and "&co" not in raw and "/" not in raw.split("q=", 1)[1].split("&", 1)[0]


@pytest.mark.asyncio
async def test_the_mcp_tool_keeps_its_text_argument_and_returns_the_embedding():
    from src.security.output_sanitizer import OutputSanitizer
    from src.tool_dispatcher import ToolDispatcher
    from src.tools import uss_embed

    dispatcher = ToolDispatcher(_settings(), admin=True)
    seen = _capture(dispatcher)
    handler = uss_embed.create_handler(dispatcher, OutputSanitizer())

    assert list(inspect.signature(handler).parameters) == ["text"]
    out = await handler(text=TEXT)

    assert seen[-1].url.params.get("q") == TEXT
    assert out["embedding"] == [0.1, 0.2]
