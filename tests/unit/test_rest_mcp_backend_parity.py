"""ETDI-1.0.2429 RED (AC-ETDI-1.0.557, design v0.509): a REST call to a raw-dispatched tool reaches its backend through
the tool's own MCP handler, so each tool has one backend payload contract by construction.

AC-.557: "Every REST call to a raw-dispatched tool reaches its backend through the tool's own MCP handler, so each tool
has one backend payload contract by construction, as the handler tools already do; the REST response envelope {tool,
status_code, body, elapsed_ms} is kept with the handler's result as body".

Measured at 5809a09: of the 50 raw-dispatched tools (the REST routes outside HANDLER_TOOLS and the local handlers), the
MCP handler of about 34 builds its own backend payload (llm_complete an OpenAI-shaped request, a2a_send_message an A2A
SendMessageRequest, cms_chunk conversation_id only when set) while REST sent the input model's dump.

Must fail unless, for every raw-dispatched tool, a REST call dispatches exactly the backend payload the MCP call
dispatches, with llm_complete, a2a_send_message plus cms_chunk covered explicitly plus a parametrised parity check over
all raw tools; the REST envelope keeps its shape. Mutation check: bypassing the handler turns it red.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[2]
LOCAL_HANDLERS = {"convert_pdf", "convert_pdf_to_json", "batch_extract_metadata", "batch_enrich_metadata"}
BACKEND_BODY = {"ok": True, "results": [{"id": "r1"}]}

# Arguments a handler's own validation accepts where a type-derived sample is not enough.
OVERRIDES = {
    "audit_search_cves": {"cwe_id": "CWE-79"},
    "generate_taxonomy": {"tier_books": {"1": ["designing-data-intensive-applications"]}},
    "uss_fitness_batch": {"requests": [{"function_id": "fn-1"}]},
    "graph_operation": {"operation": "find_by_text", "params": {"target": "concept_name", "text": "repository pattern"}},
    # ETDI-1.0.2908/.2909 (AC-.703): the repo-level sa_* tools take a path or a snapshot, so no argument is
    # required by signature any more; the path form keeps this parity check on what it checked before.
    **{t: {"source_path": "/tmp/repo"} for t in ("sa_detect_patterns", "sa_detect_boundaries", "sa_detect_events",
                                                  "sa_detect_messaging", "sa_detect_dead_code",
                                                  "sa_extract_architecture", "sa_architecture_mapping_log")},
    "sa_build_call_graph": {"source_paths": ["/tmp/repo"]},
}


def _raw_tools() -> list[str]:
    from src.core.config import Settings
    from src.security.tool_errors import HANDLER_TOOLS
    from src.tool_dispatcher import ToolDispatcher

    return sorted(set(ToolDispatcher(Settings()).routes) - HANDLER_TOOLS - LOCAL_HANDLERS)


RAW_TOOLS = _raw_tools()


@pytest.fixture(autouse=True)
def audit_path(tmp_path, monkeypatch):
    """No test writes the live logs/audit.jsonl."""
    from src.security import tool_errors

    path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(path))
    return path


def _args(tool: str, tmp_path: Path) -> dict:
    """The handler's required arguments, sampled from its signature (paths under tmp_path), plus OVERRIDES."""
    from src import server
    from src.security.output_sanitizer import OutputSanitizer

    if tool in OVERRIDES:
        return dict(OVERRIDES[tool])
    handler = server._HANDLER_FACTORIES[tool](MagicMock(), OutputSanitizer())
    args = {}
    for name, param in inspect.signature(handler).parameters.items():
        if param.default is not inspect.Parameter.empty:
            continue
        kind = str(param.annotation)
        args[name] = (["x-1"] if "list" in kind else {} if "dict" in kind else 1 if "int" in kind else 0.5 if "float"
                      in kind else True if "bool" in kind else str(tmp_path) if ("path" in name or "dir" in name)
                      else "fencing tokens")
    return args


class _Recorder:
    """A dispatcher stand-in: records every backend call as (tool_name, payload, other kwargs); no live port."""

    def __init__(self):
        from src.core.config import Settings
        from src.tool_dispatcher import ToolDispatcher

        self._real = ToolDispatcher(Settings())
        self.calls: list[tuple] = []

    def __getattr__(self, name):
        return getattr(self._real, name)

    async def dispatch(self, tool_name, payload, **kwargs):
        self.calls.append((tool_name, payload, kwargs))
        return MagicMock(status_code=200, body=dict(BACKEND_BODY), elapsed_ms=1.0)


def _fresh_caches() -> None:
    """audit_codebase_scan dedups by payload for 300 s (module-level); each call here must reach the dispatcher."""
    from src.tools import audit_codebase_scan

    audit_codebase_scan._RECENT_RESULTS.clear()
    audit_codebase_scan._INFLIGHT.clear()


def _rest_call(tool: str, args: dict):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.tools_rest_api import create_tools_router

    _fresh_caches()
    recorder = _Recorder()
    app = FastAPI()
    app.include_router(create_tools_router(recorder))
    resp = TestClient(app, raise_server_exceptions=False).post(f"/api/v1/tools/{tool}", json=args)
    return resp, recorder.calls


async def _mcp_calls(tool: str, args: dict) -> list[tuple]:
    from fastmcp import Client

    from src.security.output_sanitizer import OutputSanitizer
    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    _fresh_caches()
    recorder = _Recorder()
    server = create_mcp_server(ToolRegistry(ROOT / "config" / "tools.yaml"), recorder, OutputSanitizer())
    async with Client(server) as client:
        result = await client.call_tool(tool, args, raise_on_error=False)
    assert not result.is_error, (tool, args, [getattr(c, "text", "") for c in result.content])
    return recorder.calls


def test_the_raw_tools_are_the_forty_nine_each_with_its_own_mcp_handler():
    from src import server

    assert len(RAW_TOOLS) == 49, RAW_TOOLS  # 50 at 5809a09; .2988 (OQ#125, AC-.730): graph_query plus uss_graph_query retired, graph_operation added
    assert not [t for t in RAW_TOOLS if t not in server._HANDLER_FACTORIES]


# ── the three named tools, explicitly ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_llm_complete_over_rest_sends_the_openai_shaped_request_mcp_sends():
    args = {"prompt": "explain fencing tokens", "system_prompt": "be brief"}
    resp, rest = _rest_call("llm_complete", args)
    mcp = await _mcp_calls("llm_complete", args)

    assert resp.status_code == 200, resp.text
    assert rest == mcp and len(rest) == 1
    payload = rest[0][1]
    assert "messages" in payload and "prompt" not in payload, payload
    assert payload["messages"][-1]["content"] == "explain fencing tokens"


@pytest.mark.asyncio
async def test_a2a_send_message_over_rest_sends_the_a2a_request_mcp_sends():
    args = {"content": "review this design"}
    resp, rest = _rest_call("a2a_send_message", args)
    mcp = await _mcp_calls("a2a_send_message", args)

    assert resp.status_code == 200, resp.text
    assert rest == mcp and len(rest) == 1
    assert "content" not in rest[0][1], "an A2A SendMessageRequest, not the input model's fields"


@pytest.mark.asyncio
@pytest.mark.parametrize("args", [{"content": "a long text"}, {"content": "a long text", "conversation_id": "c-1"}],
                         ids=["no-conversation", "conversation"])
async def test_cms_chunk_over_rest_sends_conversation_id_only_when_set_as_mcp_does(args):
    resp, rest = _rest_call("cms_chunk", args)
    mcp = await _mcp_calls("cms_chunk", args)

    assert resp.status_code == 200, resp.text
    assert rest == mcp
    assert ("conversation_id" in rest[0][1]) is ("conversation_id" in args), rest


# ── every raw tool: REST dispatches exactly what MCP dispatches ───────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", RAW_TOOLS)
async def test_rest_dispatches_exactly_what_mcp_dispatches(tool, tmp_path):
    args = _args(tool, tmp_path)
    resp, rest = _rest_call(tool, args)
    mcp = await _mcp_calls(tool, args)

    assert resp.status_code == 200, (tool, resp.text)
    assert mcp, f"{tool}: the MCP call dispatched nothing with {args}"
    assert rest == mcp, (tool, rest, mcp)


# ── the REST envelope keeps its shape, the handler's result as body ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_envelope_keeps_its_shape_with_the_handlers_result_as_body():
    from src import server
    from src.security.output_sanitizer import OutputSanitizer

    args = {"prompt": "explain fencing tokens"}
    resp, _ = _rest_call("llm_complete", args)
    expected = await server._HANDLER_FACTORIES["llm_complete"](_Recorder(), OutputSanitizer())(**args)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert set(body) == {"tool", "status_code", "body", "elapsed_ms"}
    assert (body["tool"], body["status_code"], body["body"]) == ("llm_complete", 200, expected)
