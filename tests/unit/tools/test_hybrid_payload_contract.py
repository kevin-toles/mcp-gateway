"""Every tool routed to USS-RS /v1/search/hybrid sends only fields HybridSearchRequest accepts.

unified-search-rs uss-server/src/hybrid/contract.rs marks HybridSearchRequest `#[serde(deny_unknown_fields)]` (since
7bf1475, 2026-10-26), so one unknown field makes the whole call a 422. Live 2026-11-29: after the :8081 rebuild from
cd8a899, semantic_search's `min_score` turned every call into `invalid_request` (audit error_detail: "unknown field
`min_score`"). The accepted fields are read from the Rust struct through POC_ROOT — a deliberate skip when absent.
"""

from __future__ import annotations

import importlib
import os
import re
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.security.output_sanitizer import OutputSanitizer

REPO = Path(__file__).resolve().parents[3]
CONTRACT = Path(os.environ.get("POC_ROOT", REPO.parent)) / "unified-search-rs" / "uss-server" / "src" / "hybrid" / "contract.rs"
# the external tools whose dispatch route is _HYBRID (src/tool_dispatcher.py)
HYBRID_TOOLS = ["ask", "search_in", "semantic_search", "hybrid_search", "knowledge_search", "knowledge_refine",
                "find_code_pattern", "pattern_search", "diagram_search"]


def _accepted() -> set[str]:
    if not CONTRACT.exists():
        pytest.skip(f"{CONTRACT} not present")
    body = re.search(r"pub struct HybridSearchRequest \{(.*?)\n\}", CONTRACT.read_text(), re.S).group(1)
    names = set(re.findall(r"^\s*pub (\w+):", body, re.M))
    names |= set(re.findall(r'(?:rename|alias) = "(\w+)"', body))
    return names


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", HYBRID_TOOLS)
async def test_a_hybrid_tool_sends_only_fields_uss_rs_accepts(tool):
    accepted = _accepted()
    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(body={"results": []}, status_code=200))
    handler = importlib.import_module(f"src.tools.{tool}").create_handler(dispatcher, OutputSanitizer())
    await handler(query="fencing tokens to prevent split brain")
    for call in dispatcher.dispatch.await_args_list:
        assert not set(call.args[1]) - accepted, (tool, sorted(set(call.args[1]) - accepted))


# ETDI-1.0.1768 (AC-ETDI-1.0.445, v0.261; decoupled from Phase 2 ids v0.275): uss_hydrate sends USS-RS's hydrate request
# shape — `retrieval_session_id` plus `hydrate` (uss-core/src/token_advisor.rs `HydrateRequest`, read here through
# POC_ROOT) — never a bare {"ids"} body (measured live 2026-11-29: 422 "missing field `retrieval_session_id`"). A
# collection rides in each id as USS-RS's own `{collection}_{point id}` form (hydrate.rs `plan_lookups`).
TOKEN_ADVISOR = Path(os.environ.get("POC_ROOT", REPO.parent)) / "unified-search-rs" / "uss-core" / "src" / "token_advisor.rs"


def _hydrate_request_fields() -> dict[str, str]:
    if not TOKEN_ADVISOR.exists():
        pytest.skip(f"{TOKEN_ADVISOR} not present")
    body = re.search(r"pub struct HydrateRequest \{(.*?)\n\}", TOKEN_ADVISOR.read_text(), re.S).group(1)
    return dict(re.findall(r"^\s*pub (\w+): ([^,]+),", body, re.M))


@pytest.mark.asyncio
@pytest.mark.parametrize(("args", "ids"), [
    ({"ids": ["6c6f761d-7636-5c94-8ae2-58a271eb6a74"]}, ["6c6f761d-7636-5c94-8ae2-58a271eb6a74"]),
    ({"ids": ["6c6f761d-7636-5c94-8ae2-58a271eb6a74"], "collection": "chapters"},
     ["chapters_6c6f761d-7636-5c94-8ae2-58a271eb6a74"]),
], ids=["bare", "with_collection"])
async def test_uss_hydrate_sends_uss_rs_hydrate_request_shape(args, ids):
    fields = _hydrate_request_fields()
    assert fields == {"retrieval_session_id": "String", "hydrate": "Vec<String>"}, fields
    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(body={"items": []}, status_code=200))
    await importlib.import_module("src.tools.uss_hydrate").create_handler(dispatcher, OutputSanitizer())(**args)
    payload = dispatcher.dispatch.await_args.args[1]
    assert set(payload) == set(fields), payload
    assert isinstance(payload["retrieval_session_id"], str) and payload["hydrate"] == ids, payload
