"""ETDI-1.0.3360 RED (AC-ETDI-1.0.782; §9 OQ#149 v1.221 first-uncached-answer (a)): the mcp-gateway call-graph tool passes
a job handle through and polls by job_id.

AC-.782: "a call-graph request over at most 2,000 source files answers inline with page 1 …; a larger one returns a job
handle within 5 s … with progress plus an expected wait …; the mcp-gateway exposes the handle plus a poll". Wire shape
from the SAS session (local_34aba7e1, SAS .3355-.3358 at 9a95b18/737ed7a, 2026-12-22): a poll is the same route,
POST /v1/analysis/call-graph, with body {"job_id"} only; the handle is 202 {job_id, state queued|running, progress
{files_parsed, files_total|null}, expected_wait_s|null, expected_wait_basis}; a poll while queued or running is 200 with
the same body; done is 200 with page 1 (v1.213) plus job_id and state done; failed is 200 {job_id, state failed,
reason {status, code, message}}; an unknown job is 404 job_not_found; a full job table is 503 job_table_full. Must fail
unless each reaches the tool result unchanged (errors named) and a caller's job_id is sent as a body holding job_id only.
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

JOB = "3f1c9a0be2d84c7aa51e6b0d9c2f4e18"

QUEUED = {"job_id": JOB, "state": "queued", "progress": {"files_parsed": 0, "files_total": None},
          "expected_wait_s": None, "expected_wait_basis": "no_measurement_yet"}
RUNNING = {"job_id": JOB, "state": "running", "progress": {"files_parsed": 2150, "files_total": 8609},
           "expected_wait_s": 945.0, "expected_wait_basis": "last_build_of_this_repository"}
DONE = {"job_id": JOB, "state": "done",
        "links": [{"caller": "pkg/a.go#Run", "callee": "pkg/b.go#Step", "confidence": "high"}],
        "nodes": [{"id": "pkg/a.go#Run"}, {"id": "pkg/b.go#Step"}],
        "page": 1, "page_count": 2, "has_more": True, "cursor": "v1.ZGln.c25hcA.300",
        "summary": {"total_calls": 2, "distinct_callers": 2, "by_directory": [], "by_module": [],
                    "page_count": 2, "has_more": True},
        "warnings": [], "repo_id": "physics/molecular", "complete": True, "incompleteness": [],
        "measured_accuracy": {"precision": 0.97}}
FAILED = {"job_id": JOB, "state": "failed",
          "reason": {"status": 504, "code": "analysis_timeout", "message": "build exceeded its wall time"}}


def _handler(answer):
    from src.tools.sa_build_call_graph import create_handler

    dispatcher = ToolDispatcher(Settings())
    dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    return create_handler(dispatcher, OutputSanitizer())


def test_the_input_schema_takes_job_id():
    from src.models.schemas import SACallGraphInput

    params = inspect.signature(_handler(lambda r: httpx.Response(200, json={}))).parameters
    assert "job_id" in params
    assert "job_id" in SACallGraphInput.model_fields
    assert SACallGraphInput(job_id=JOB).job_id == JOB
    assert SACallGraphInput(source_paths=["/src"]).job_id == ""


@pytest.mark.asyncio
async def test_the_handle_reaches_the_tool_result_unchanged():
    handler = _handler(lambda request: httpx.Response(202, json=copy.deepcopy(QUEUED)))
    assert await handler(source_paths=["/repo/physics"]) == QUEUED


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [RUNNING, DONE, FAILED], ids=["running", "done", "failed"])
async def test_a_poll_sends_job_id_only_and_returns_the_state_unchanged(state):
    bodies: list[dict] = []

    def answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=copy.deepcopy(state))

    handler = _handler(answer)
    assert "job_id" in inspect.signature(handler).parameters, "the tool takes no job_id"
    result = await handler(job_id=JOB)
    assert bodies == [{"job_id": JOB}], bodies
    assert result == state


@pytest.mark.asyncio
async def test_a_request_without_job_id_sends_none():
    bodies: list[dict] = []

    def answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(202, json=copy.deepcopy(QUEUED))

    await _handler(answer)(source_paths=["/repo/physics"])
    assert "job_id" not in bodies[0], bodies[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("status,code", [(404, "job_not_found"), (503, "job_table_full")])
async def test_each_typed_job_refusal_reaches_the_caller_named(status, code):
    from fastmcp.exceptions import ToolError

    body = {"job_not_found": {"code": "job_not_found", "error": "no such call-graph job"},
            "job_table_full": {"code": "job_table_full", "error": "call-graph job table full"}}[code]
    handler = _handler(lambda request: httpx.Response(status, json=copy.deepcopy(body)))
    assert "job_id" in inspect.signature(handler).parameters, "the tool takes no job_id"
    try:
        result = await handler(job_id=JOB)
    except ToolError as exc:
        assert code in str(exc), str(exc)
    else:
        assert code in json.dumps(result), result
