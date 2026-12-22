"""ETDI-1.0.3343 RED (AC-ETDI-1.0.779; §9 OQ#149, ETDI v1.213 page contract plus v1.214 implementation rulings): the
mcp-gateway call-graph tool passes paging through.

v1.214 (3): "a page request is the same route plus body with an opaque cursor"; (1) "the gateway exposes pages only"
(page_mode whole is for internal baseline plus diagnostic callers); (4) a page carries links, the nodes they name,
cursor, has_more, page, page_count, outcomes plus measured_accuracy, plus summary on page 1 only; refusals 400
cursor_query_mismatch, 400 bad_cursor, 409 answer_changed, 410 answer_expired. Must fail unless a recorded SAS page
reaches the tool result unchanged, the tool sends a caller's cursor back to SAS with the same body, the tool's input
schema takes `cursor` but no `page_mode`, plus each typed refusal reaches the caller as an error naming its code.
No live port: SAS is an httpx mock.
"""

from __future__ import annotations

import copy
import inspect
import json

import httpx
import pytest

from src.core.config import Settings
from src.security.output_sanitizer import OutputSanitizer
from src.tool_dispatcher import ToolDispatcher

CURSOR = "v1.Zm9vYmFy.c2hhcA.300"   # opaque to the gateway

PAGE_1 = {
    "links": [{"caller": "pkg/a.go#Run", "callee": "pkg/b.go#Step", "confidence": "high"}],
    "nodes": [{"id": "pkg/a.go#Run", "file": "pkg/a.go"}, {"id": "pkg/b.go#Step", "file": "pkg/b.go"}],
    "cursor": CURSOR, "has_more": True, "page": 1, "page_count": 2,
    "outcomes": {"complete": True}, "measured_accuracy": {"precision": 0.97},
    "coverage": {"files_read": 2}, "generated_files": [], "warnings": [], "entry_points": ["pkg/a.go#Run"],
    "summary": {"total_calls": 2, "distinct_callers": 2,
                "by_directory": [{"key": "pkg", "calls": 2}], "by_module": [{"key": "pkg", "calls": 2}],
                "page_count": 2, "has_more": True},
}
PAGE_2 = {
    "links": [{"caller": "pkg/b.go#Step", "callee": "pkg/b.go#Done", "confidence": "high"}],
    "nodes": [{"id": "pkg/b.go#Step", "file": "pkg/b.go"}, {"id": "pkg/b.go#Done", "file": "pkg/b.go"}],
    "cursor": "", "has_more": False, "page": 2, "page_count": 2,
    "outcomes": {"complete": True}, "measured_accuracy": {"precision": 0.97},
    "total_calls": 2, "distinct_callers": 2,
}


def _handler(answer):
    from src.tools.sa_build_call_graph import create_handler

    dispatcher = ToolDispatcher(Settings())
    dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    return create_handler(dispatcher, OutputSanitizer())


@pytest.mark.asyncio
async def test_page_one_reaches_the_tool_result_unchanged():
    handler = _handler(lambda request: httpx.Response(200, json=PAGE_1))
    assert await handler(source_paths=["/src"]) == PAGE_1


@pytest.mark.asyncio
async def test_a_callers_cursor_goes_back_to_sas_with_the_same_body():
    bodies: list[dict] = []

    def answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=PAGE_2 if "cursor" in bodies[-1] else PAGE_1)

    handler = _handler(answer)
    assert "cursor" in inspect.signature(handler).parameters, "the tool takes no cursor"
    first = await handler(source_paths=["/src"], repo_id="r")
    second = await handler(source_paths=["/src"], repo_id="r", cursor=first["cursor"])
    assert "cursor" not in bodies[0], bodies[0]
    assert bodies[1].get("cursor") == CURSOR, bodies[1]
    assert {k: v for k, v in bodies[1].items() if k != "cursor"} == bodies[0]
    assert second == PAGE_2


@pytest.mark.asyncio
async def test_the_tool_never_asks_for_a_whole_answer():
    bodies: list[dict] = []

    def answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=PAGE_1)

    await _handler(answer)(source_paths=["/src"])
    assert "page_mode" not in bodies[0]


def test_the_input_schema_takes_cursor_but_no_page_mode():
    from src.models.schemas import SACallGraphInput
    from src.tools.sa_build_call_graph import create_handler

    params = inspect.signature(create_handler(ToolDispatcher(Settings()), OutputSanitizer())).parameters
    assert "cursor" in params
    assert "page_mode" not in params
    assert SACallGraphInput(source_paths=["/src"], cursor=CURSOR).cursor == CURSOR
    assert SACallGraphInput(source_paths=["/src"]).cursor == ""
    assert "page_mode" not in SACallGraphInput.model_fields


@pytest.mark.asyncio
@pytest.mark.parametrize("status,code", [(400, "cursor_query_mismatch"), (400, "bad_cursor"),
                                         (409, "answer_changed"), (410, "answer_expired")])
async def test_each_typed_refusal_reaches_the_caller_named(status, code):
    from fastmcp.exceptions import ToolError

    body = {"code": code, "error": f"{code} for this cursor"}   # SAS's typed refusal body: code plus error
    handler = _handler(lambda request: httpx.Response(status, json=copy.deepcopy(body)))
    assert "cursor" in inspect.signature(handler).parameters, "the tool takes no cursor"
    try:
        result = await handler(source_paths=["/src"], cursor=CURSOR)
    except ToolError as exc:
        assert code in str(exc), str(exc)
    else:
        assert code in json.dumps(result), result
