"""ETDI-1.0.1810/.1812 (AC-ETDI-1.0.459, v0.275; user decision B1 (a), 2026-11-30): mcp-gateway is the Admin MCP Service
and returns the full internal shape again. The external contract (src/security/external_contract.py) stays in the repo,
dormant — importable, never called — as the seed of the Phase 2 Client-side service.

Bodies are the oq95 fixture's real USS-RS shapes (REST vs gRPC). The ring fixture carries rings, score plus edge_type;
path_types, returned plus total_reached are traverse fields; token_count, token_warning plus domain are hydrate's.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.security.output_sanitizer import OutputSanitizer

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = json.loads((ROOT / "tests" / "fixtures" / "uss_responses_oq95.json").read_text())
# AC-ETDI-1.0.495 (v0.366; strict since ETDI-1.0.2119): a USS-RS search body carries the two status words; the oq95
# recording predates them (USS-RS .2108/.2109).
FIXTURE["hybrid"] = {**FIXTURE["hybrid"], "execution_status": "complete", "retrieval_outcome": "results"}
FIXTURE["ring"] = {**FIXTURE["ring"], "execution_status": "complete", "retrieval_outcome": "results"}
CALLS = [
    ("uss_ring_search", {"q": FIXTURE["query"]}, "ring", {"rings", "score", "edge_type"}),
    ("uss_graph_traverse", {"start_node": FIXTURE["traverse"]["start_node_id"]}, "traverse",
     {"path_types", "returned", "total_reached"}),
    ("uss_hydrate", {"ids": ["not-a-point-id"]}, "hydrate", {"token_count", "token_warning", "domain"}),
]


def _keys(v, acc):
    if isinstance(v, dict):
        for k, x in v.items():
            acc.add(k)
            _keys(x, acc)
    elif isinstance(v, list):
        for x in v:
            _keys(x, acc)
    return acc


def _dispatcher(body: str):
    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(body=copy.deepcopy(FIXTURE[body]), status_code=200,
                                                           elapsed_ms=1.0))
    return dispatcher


@pytest.fixture
def contract_never_called(monkeypatch):
    """Every shaping function of the dormant external contract raises if anything calls it."""
    from src.security import external_contract

    def called(*args, **kwargs):
        raise AssertionError("the dormant external contract was called")

    for name in ("project", "outbound", "refuse_raw_point_ids"):
        monkeypatch.setattr(external_contract, name, called)


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "args", "body", "kept"), CALLS, ids=[c[0] for c in CALLS])
async def test_an_admin_mcp_call_returns_the_full_internal_shape(tool, args, body, kept, contract_never_called):
    from fastmcp import Client

    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    server = create_mcp_server(ToolRegistry(ROOT / "config" / "tools.yaml"), _dispatcher(body), OutputSanitizer())
    async with Client(server) as client:
        result = await client.call_tool(tool, args, raise_on_error=False)
    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert not result.is_error, text
    found = _keys(json.loads(text), set())
    assert kept <= found, sorted(kept - found)


@pytest.mark.parametrize(("tool", "args", "body", "kept"), CALLS, ids=[c[0] for c in CALLS])
def test_an_admin_rest_call_returns_the_full_internal_shape(tool, args, body, kept, contract_never_called):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.core.config import Settings
    from src.tool_dispatcher import ToolDispatcher
    from src.tools_rest_api import create_tools_router

    dispatcher = ToolDispatcher(Settings())
    dispatcher.dispatch = _dispatcher(body).dispatch
    app = FastAPI()
    app.include_router(create_tools_router(dispatcher))
    resp = TestClient(app, raise_server_exceptions=False).post(f"/api/v1/tools/{tool}", json=args)
    assert resp.status_code == 200, resp.text
    found = _keys(resp.json()["body"], set())
    assert kept <= found, sorted(kept - found)


def test_the_external_contract_is_importable_but_no_gateway_module_uses_it():
    """Importable; and no gateway module imports it (checked on each module's syntax tree, so a docstring that names it
    does not count). The handler-level tests above also make every shaping function raise if called."""
    import ast
    import importlib

    importlib.import_module("src.security.external_contract")

    def imports_it(path: Path) -> bool:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module == "src.security.external_contract":
                return True
            if isinstance(node, ast.ImportFrom) and node.module == "src.security" and any(
                    a.name == "external_contract" for a in node.names):
                return True
            if isinstance(node, ast.Import) and any(a.name == "src.security.external_contract" for a in node.names):
                return True
        return False

    users = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "src").rglob("*.py")
                   if p.name != "external_contract.py" and imports_it(p))
    assert not users, users


# ETDI-1.0.1849 (AC-ETDI-1.0.467, v0.287): a ring search that ran and found nothing answers 200 with `ring_0: null`
# plus `rings: {}` (BEH-11.04 step 1: never a placeholder hit), and the Admin gateway passes that through unchanged —
# not an error, and not a filler hit. Also an absent ring_0 (a reader that drops nulls).
# AC-ETDI-1.0.495 (v0.366): USS-RS's search bodies carry the two status words.
_NO_RESULTS = {"execution_status": "complete", "retrieval_outcome": "no_results"}


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [{"ring_0": None, "rings": {}, **_NO_RESULTS}, {"rings": {}, **_NO_RESULTS}],
                         ids=["ring_0_null", "ring_0_absent"])
async def test_the_admin_gateway_passes_an_empty_ring_result_through_unchanged(empty):
    from fastmcp import Client

    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(body=copy.deepcopy(empty), status_code=200))
    server = create_mcp_server(ToolRegistry(ROOT / "config" / "tools.yaml"), dispatcher, OutputSanitizer())
    async with Client(server) as client:
        result = await client.call_tool("uss_ring_search", {"q": "nothing matches this"}, raise_on_error=False)
    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert not result.is_error, text
    assert json.loads(text) == empty, text
