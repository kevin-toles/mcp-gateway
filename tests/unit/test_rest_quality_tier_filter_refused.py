"""ETDI-1.0.2421 pin test (AC-ETDI-1.0.532, restated v0.504, orchestrator triage): the REST tools edge already refuses
quality_tier_filter.

"a REST POST to hybrid_search or knowledge_refine carrying quality_tier_filter ([1] or null), admin plus non-admin,
answers 400 {"error":"invalid_request"} naming no field (AC-.452, BEH-11.11 step 8), makes no dispatch, plus its audit
entry names quality_tier_filter; the same call without it dispatches as before; passes on its parent (7ddbc38);
mutation check: re-adding the parameter to either handler turns it red"

Both tools are HANDLER_TOOLS: the REST route runs the tool's own handler, which no longer takes the parameter (.2366),
so the call fails before any dispatch. The visible error stays coarse; the detail goes to the audit log only.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

FIELD = "quality_tier_filter"
TOOLS = ["hybrid_search", "knowledge_refine"]


@pytest.fixture(autouse=True)
def audit_path(tmp_path, monkeypatch):
    """No test writes the live logs/audit.jsonl."""
    from src.security import tool_errors

    path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(path))
    return path


def _rest(admin: bool):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.core.config import Settings
    from src.tool_dispatcher import ToolDispatcher
    from src.tools_rest_api import create_tools_router

    dispatcher = ToolDispatcher(Settings(), admin=admin)
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(
        status_code=200, elapsed_ms=1.0,
        body={"results": [], "total": 0, "execution_status": "complete", "retrieval_outcome": "no_results"}))
    app = FastAPI()
    app.include_router(create_tools_router(dispatcher))
    return TestClient(app, raise_server_exceptions=False), dispatcher


@pytest.mark.parametrize("admin", [True, False], ids=["admin", "non-admin"])
@pytest.mark.parametrize("value", [[1], None], ids=["1", "null"])
@pytest.mark.parametrize("tool", TOOLS)
def test_a_rest_call_carrying_it_is_a_coarse_400_with_no_dispatch_and_the_audit_names_it(tool, value, admin,
                                                                                         audit_path):
    client, dispatcher = _rest(admin)
    resp = client.post(f"/api/v1/tools/{tool}", json={"query": "dependency injection", FIELD: value})

    assert (resp.status_code, resp.json()) == (400, {"error": "invalid_request"}), resp.text
    assert FIELD not in resp.text, "the visible error names no field (AC-.452)"
    dispatcher.dispatch.assert_not_awaited()
    entries = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert any(e.get("error_code") == "invalid_request" and FIELD in json.dumps(e) for e in entries), entries


@pytest.mark.parametrize("admin", [True, False], ids=["admin", "non-admin"])
@pytest.mark.parametrize("tool", TOOLS)
def test_the_same_call_without_it_dispatches_as_before(tool, admin):
    client, dispatcher = _rest(admin)
    # bloom_tier_filter no longer rides along: it is retired too (§9 OQ#118 (c), AC-ETDI-1.0.668)
    resp = client.post(f"/api/v1/tools/{tool}", json={"query": "dependency injection"})

    assert resp.status_code == 200, resp.text
    dispatcher.dispatch.assert_awaited_once()
    payload = dispatcher.dispatch.await_args.args[1]
    assert FIELD not in payload and payload["query"] == "dependency injection"
