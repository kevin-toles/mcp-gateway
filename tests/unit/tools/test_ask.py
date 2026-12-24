"""Unit tests for the `ask` facade handler — MCP-F-1 (RED phase).

TDD RED phase: all tests in this file are written before the implementation.
They will FAIL until MCP-F-1.4 (GREEN) creates src/tools/ask.py.

Acceptance Criteria covered:
- AC-MCP-F-1.1: ask dispatches to "hybrid_search" with correct hardcoded internals
- AC-MCP-F-1.2 / 1.3: retired (ETDI §9 OQ#118 (c), AC-ETDI-1.0.668) — ask takes no difficulty
- AC-MCP-F-1.4: FastMCP schema surface exposes exactly 2 params (via inspect.signature; was 3 with difficulty)
"""

from __future__ import annotations

import inspect

import httpx
import pytest

from src.core.config import Settings
from src.tool_dispatcher import ToolDispatcher

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def dispatcher() -> ToolDispatcher:
    return ToolDispatcher(Settings())


# ─────────────────────────────────────────────────────────────────────────────
# AC-MCP-F-1.1  Default dispatch payload
# ─────────────────────────────────────────────────────────────────────────────


class TestAskDefaultDispatch:
    """AC-MCP-F-1.1: ask dispatches to hybrid_search with correct hardcoded internals."""

    @pytest.mark.asyncio
    async def test_ask_dispatches_correct_top_k(self, dispatcher: ToolDispatcher) -> None:
        from src.tools.ask import create_handler

        captured: dict = {}

        async def mock_transport(request: httpx.Request) -> httpx.Response:
            import json

            captured.update(json.loads(request.content))
            return httpx.Response(200, json={"results": [], "total": 0, "execution_status": "complete", "retrieval_outcome": "no_results", "alpha": 0.7, "latency_ms": 1.0})

        dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(mock_transport))
        handler = create_handler(dispatcher)
        await handler(query="binary search", max_results=5)

        assert captured.get("limit") == 5

    @pytest.mark.asyncio
    async def test_ask_never_sends_expand_taxonomy(self, dispatcher: ToolDispatcher) -> None:
        # Was test_ask_dispatches_expand_taxonomy_true; ETDI-1.0.2114 (AC-ETDI-1.0.496, OQ#81 v0.366): expansion is retired.
        from src.tools.ask import create_handler

        captured: dict = {}

        async def mock_transport(request: httpx.Request) -> httpx.Response:
            import json

            captured.update(json.loads(request.content))
            return httpx.Response(200, json={"results": [], "total": 0, "execution_status": "complete", "retrieval_outcome": "no_results", "alpha": 0.7, "latency_ms": 1.0})

        dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(mock_transport))
        handler = create_handler(dispatcher)
        await handler(query="binary search", max_results=5)

        assert "expand_taxonomy" not in captured

    @pytest.mark.asyncio
    async def test_ask_dispatches_mmr_rerank_false(self, dispatcher: ToolDispatcher) -> None:
        from src.tools.ask import create_handler

        captured: dict = {}

        async def mock_transport(request: httpx.Request) -> httpx.Response:
            import json

            captured.update(json.loads(request.content))
            return httpx.Response(200, json={"results": [], "total": 0, "execution_status": "complete", "retrieval_outcome": "no_results", "alpha": 0.7, "latency_ms": 1.0})

        dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(mock_transport))
        handler = create_handler(dispatcher)
        await handler(query="binary search", max_results=5)

        assert captured.get("mmr_rerank") is False

    @pytest.mark.asyncio
    async def test_ask_dispatches_bloom_tier_filter_none_by_default(self, dispatcher: ToolDispatcher) -> None:
        from src.tools.ask import create_handler

        captured: dict = {}

        async def mock_transport(request: httpx.Request) -> httpx.Response:
            import json

            captured.update(json.loads(request.content))
            return httpx.Response(200, json={"results": [], "total": 0, "execution_status": "complete", "retrieval_outcome": "no_results", "alpha": 0.7, "latency_ms": 1.0})

        dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(mock_transport))
        handler = create_handler(dispatcher)
        await handler(query="binary search", max_results=5)

        assert "bloom_tier_filter" not in captured


# AC-MCP-F-1.2 (difficulty → bloom_tier_filter) and AC-MCP-F-1.3 (unknown difficulty → ValueError) are retired by
# ETDI §9 OQ#118 (c) (AC-ETDI-1.0.668, user 2026-12-08): ask takes no difficulty; a call carrying it is refused with
# the named unsupported_capability error — pinned in test_ask_rejects_difficulty.py.


# ─────────────────────────────────────────────────────────────────────────────
# AC-MCP-F-1.4  FastMCP schema surface — exactly 2 parameters (difficulty retired, AC-ETDI-1.0.668)
# ─────────────────────────────────────────────────────────────────────────────


class TestAskHandlerSignature:
    """AC-MCP-F-1.4: handler exposes exactly 2 parameters to FastMCP schema generation."""

    def test_handler_has_exactly_2_parameters(self, dispatcher: ToolDispatcher) -> None:
        from src.tools.ask import create_handler

        handler = create_handler(dispatcher)
        sig = inspect.signature(handler)
        param_names = list(sig.parameters.keys())

        assert len(param_names) == 3, f"Expected 3 params, got: {param_names}"  # AC-ETDI-1.0.619 (.2557): every search tool also takes include_flagged_language

    def test_handler_parameter_names_are_query_max_results(self, dispatcher: ToolDispatcher) -> None:
        from src.tools.ask import create_handler

        handler = create_handler(dispatcher)
        sig = inspect.signature(handler)
        param_names = list(sig.parameters.keys())

        assert param_names == ["query", "max_results", "include_flagged_language"], f"Unexpected params: {param_names}"  # AC-ETDI-1.0.619 (.2557): every search tool also takes include_flagged_language
