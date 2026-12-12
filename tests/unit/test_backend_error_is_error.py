"""ETDI-1.0.2949 RED (AC-ETDI-1.0.714): a backend error fails the Admin MCP call (is_error) with the backend's body kept.

Found triaging .2941/.2942 (orchestrator ruling 2026-12-10): the non-handler tools return ``sanitizer.sanitize(
result.body)`` without looking at ``result.status_code``, so a backend 4xx/5xx body reached the agent as a normal
result with is_error false. The Admin path keeps "a correct is_error" among its safety rules (BEH-11.11 step 8,
v0.275), so that is a bug. The REST tools route already answers the backend's own status (AC-ETDI-1.0.465).

Must fail unless every non-handler tool registered on the Admin MCP server, given a backend that answers an error
status, fails the call (is_error true) with the backend body's text in the result — one shared layer, not 50 modules.
Out of scope, by contract: the five local launcher tools (convert_pdf, convert_youtube, batch_enrich_metadata,
batch_extract_metadata, push_to_github) start a local script and answer with its launch status or a per-file summary,
not a backend body. No live port plus no process: the dispatcher is a mock, the code-orchestrator health probe is
answered here, and any subprocess launch fails the test.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from src.security.output_sanitizer import OutputSanitizer
from src.security.tool_errors import HANDLER_TOOLS

ROOT = Path(__file__).resolve().parents[2]
MARKER = "backend-detail-7f3a"
BODY = {"error": "backend_rejected", "detail": f"{MARKER}: the backend's own reason"}

# Arguments a tool needs beyond the schema-derived defaults to get as far as its backend call.
OVERRIDES: dict[str, dict] = {
    "audit_search_cves": {"cwe_id": "CWE-89"},
    "generate_taxonomy": {"tier_books": {"architecture": ["book.json"]}},
    "uss_fitness_batch": {"requests": [{}]},
    "graph_operation": {"operation": "schema_summary"},
    "sa_build_call_graph": {"source_paths": ["src"]},
    **{t: {"source_path": "src"} for t in (
        "sa_architecture_mapping_log", "sa_detect_boundaries", "sa_detect_dead_code",
        "sa_detect_events", "sa_detect_messaging", "sa_detect_patterns", "sa_extract_architecture")},
}
LAUNCHERS = frozenset({"convert_pdf", "convert_youtube", "batch_enrich_metadata", "batch_extract_metadata",
                       "push_to_github"})


@pytest.fixture(autouse=True)
def audit_path(tmp_path, monkeypatch):
    """No test writes the live logs/audit.jsonl."""
    from src.security import tool_errors

    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(tmp_path / "audit.jsonl"))


@pytest.fixture(autouse=True)
def fresh_scan_cache():
    """audit_codebase_scan keeps recent results for a TTL; each test starts with none."""
    from src.tools import audit_codebase_scan

    audit_codebase_scan._RECENT_RESULTS.clear()
    audit_codebase_scan._INFLIGHT.clear()
    yield
    audit_codebase_scan._RECENT_RESULTS.clear()
    audit_codebase_scan._INFLIGHT.clear()


@pytest.fixture(autouse=True)
def no_health_probe(monkeypatch):
    """convert_pdf, convert_youtube plus batch_enrich_metadata probe code-orchestrator's /health on their own client:
    answer it here, so nothing dials a port."""
    async def healthy(self, url, *args, **kwargs):
        return httpx.Response(200, json={"status": "ok"}, request=httpx.Request("GET", str(url)))

    monkeypatch.setattr(httpx.AsyncClient, "get", healthy)


@pytest.fixture(autouse=True)
def no_process(monkeypatch):
    """No tool under test may start a process (a launcher reached here would open Terminal.app)."""
    import asyncio
    import os
    import subprocess

    def refused(*args, **kwargs):
        raise AssertionError(f"a tool tried to start a process: {args[:1]}")

    async def refused_async(*args, **kwargs):
        refused(*args)

    class RefusedPopen(subprocess.Popen):   # a class, so `Popen[bytes]` annotations still evaluate
        def __init__(self, *args, **kwargs):
            refused(*args)

    monkeypatch.setattr(subprocess, "Popen", RefusedPopen)
    for target, name in ((subprocess, "run"), (os, "system")):
        monkeypatch.setattr(target, name, refused)
    for name in ("create_subprocess_exec", "create_subprocess_shell"):
        monkeypatch.setattr(asyncio, name, refused_async)


def _value(schema: dict, defs: dict):
    if "$ref" in schema:
        return _value(defs[schema["$ref"].split("/")[-1]], defs)
    if "enum" in schema:
        return schema["enum"][0]
    if "default" in schema:
        return schema["default"]
    for key in ("anyOf", "oneOf"):
        if key in schema:
            options = [s for s in schema[key] if s.get("type") != "null"]
            return _value(options[0], defs) if options else None
    if schema.get("type") == "array":
        return [_value(schema.get("items") or {"type": "string"}, defs)]
    return {"string": "x", "integer": 1, "number": 1.0, "boolean": False,
            "object": {}}.get(schema.get("type"), "x")


def _args(tool) -> dict:
    schema = tool.inputSchema or {}
    defs = schema.get("$defs", {})
    props = schema.get("properties", {})
    args = {name: _value(props[name], defs) for name in schema.get("required", [])}
    args.update(OVERRIDES.get(tool.name, {}))
    return args


def _server(status: int):
    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(status_code=status, body=json.loads(json.dumps(BODY)),
                                                           headers={}, elapsed_ms=1.0))
    dispatcher._try_auto_start = AsyncMock(return_value=True)
    return create_mcp_server(ToolRegistry(ROOT / "config" / "tools.yaml"), dispatcher, OutputSanitizer()), dispatcher


def _non_handler_tools() -> list[str]:
    from src.tool_registry import ToolRegistry

    return sorted(t.name for t in ToolRegistry(ROOT / "config" / "tools.yaml").list_all() if t.name not in HANDLER_TOOLS
                  and t.name not in LAUNCHERS)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [422, 500])
@pytest.mark.parametrize("name", _non_handler_tools())
async def test_a_backend_error_fails_the_mcp_call_with_its_body(name, status):
    from fastmcp import Client

    server, dispatcher = _server(status)
    async with Client(server) as client:
        tool = next(t for t in await client.list_tools() if t.name == name)
        result = await client.call_tool(name, _args(tool), raise_on_error=False)
    text = " ".join(getattr(c, "text", "") or "" for c in result.content)
    assert dispatcher.dispatch.call_count >= 1, f"{name} never reached its backend: {text[:300]}"
    assert result.is_error, f"{name}: a backend {status} came back as a normal result: {text[:300]}"
    assert MARKER in text, f"{name}: the backend's body was lost: {text[:300]}"


@pytest.mark.asyncio
async def test_a_backend_success_is_still_a_normal_result():
    from fastmcp import Client

    server, dispatcher = _server(200)
    dispatcher.dispatch.return_value.body = {"ok": True, "marker": MARKER}
    async with Client(server) as client:
        result = await client.call_tool("sa_detect_patterns", {"source_path": "src"}, raise_on_error=False)
    text = " ".join(getattr(c, "text", "") or "" for c in result.content)
    assert not result.is_error, text[:300]
    assert MARKER in text


@pytest.mark.asyncio
async def test_a_backend_error_is_not_kept_as_a_recent_scan_result():
    """audit_codebase_scan's recent-result cache: an error answer must not be served again for the TTL."""
    from fastmcp import Client

    server, dispatcher = _server(500)
    async with Client(server) as client:
        for _ in range(2):
            result = await client.call_tool("audit_codebase_scan", {"source_path": "x"}, raise_on_error=False)
            assert result.is_error
    assert dispatcher.dispatch.call_count == 2
