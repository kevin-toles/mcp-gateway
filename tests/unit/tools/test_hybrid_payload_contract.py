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
