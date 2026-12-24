"""ask makes one upstream search and adds no difficulty marker (restated by ETDI §9 OQ#118 (c), AC-ETDI-1.0.668).

Was: the AC-.492 fallback (mcp-gateway 8d5d393 / 71e211e, OQ#118 interim) — ask(query, difficulty=…) with an empty
filtered answer searched once more without ``bloom_tier_filter`` and marked the result ``difficulty_filter``. OQ#118 is
DECIDED (c) (user 2026-12-08): difficulty is retired, a call carrying it is refused with the named
unsupported_capability error (test_ask_rejects_difficulty.py), so the fallback has nothing to fall back from. What
stays true: every ask makes exactly one upstream call, an empty answer is an honest empty, a failed call fails the tool
call, and no answer carries a ``difficulty_filter`` marker, Admin or Client-side.
"""

from __future__ import annotations

import copy
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastmcp.exceptions import ToolError

QUERY = "REST vs gRPC: when should I choose one over the other?"


def _result(body: dict, status: int = 200):
    return MagicMock(body=copy.deepcopy(body), status_code=status, elapsed_ms=1.0)


def _hit(i: int, tier=None, *, missing: bool = False) -> dict:
    payload = {"chapter_title": f"Chapter {i}", "content": f"text {i}"}
    if not missing:
        payload["bloom_tier_level"] = tier
    return {"id": f"ch-{i}", "score": 0.9 - i / 100, "payload": payload, "bloom_tier_level": None}


def _ask(*results):
    from src.tools.ask import create_handler

    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(side_effect=list(results))
    return create_handler(dispatcher), dispatcher


def _payloads(dispatcher) -> list[dict]:
    return [c.args[1] for c in dispatcher.dispatch.await_args_list]


EMPTY = {"results": [], "total": 0, "execution_status": "complete", "retrieval_outcome": "no_results"}


# ── one upstream call, no marker ──────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_no_difficulty_makes_exactly_one_call_and_adds_no_marker():
    body = {"results": [], "total": 0, "execution_status": "complete", "retrieval_outcome": "no_results"}  # AC-ETDI-1.0.495 (v0.366): USS-RS's search bodies carry the two status words
    ask, dispatcher = _ask(_result(body))

    out = await ask(query=QUERY)

    assert dispatcher.dispatch.await_count == 1
    assert "bloom_tier_filter" not in _payloads(dispatcher)[0]
    assert out == body


@pytest.mark.asyncio
async def test_an_empty_answer_is_an_honest_empty_with_one_call_and_no_marker():
    ask, dispatcher = _ask(_result(EMPTY), _result({"results": [_hit(1)], "total": 1, "execution_status": "complete", "retrieval_outcome": "results"}))

    out = await ask(query=QUERY)

    assert dispatcher.dispatch.await_count == 1, "no second, unfiltered search"
    assert out["results"] == []
    assert "difficulty_filter" not in out


@pytest.mark.asyncio
async def test_a_non_empty_answer_makes_exactly_one_call_and_adds_no_marker():
    body = {"results": [_hit(1, tier=2)], "total": 1, "execution_status": "complete", "retrieval_outcome": "results"}  # AC-ETDI-1.0.495 (v0.366): USS-RS's search bodies carry the two status words
    ask, dispatcher = _ask(_result(body))

    out = await ask(query=QUERY)

    assert dispatcher.dispatch.await_count == 1
    assert out == body


# ── a failed call is an error ─────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_failed_call_fails_the_tool_call():
    ask, _ = _ask(_result({"error": "upstream exploded", "detail": "neo4j"}, status=503))

    with pytest.raises(ToolError, match="upstream exploded"):   # v0.706 (AC-ETDI-1.0.715): USS-RS's own body
        await ask(query=QUERY)


@pytest.mark.asyncio
async def test_an_unreachable_backend_fails_the_tool_call():
    from src.core.errors import BackendUnavailableError

    from src.tools.ask import create_handler

    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(side_effect=[BackendUnavailableError("unified-search-rs", "down")])
    ask = create_handler(dispatcher)

    with pytest.raises(ToolError, match="unavailable"):
        await ask(query=QUERY)


# ── no marker anywhere ────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_no_marker_on_the_admin_answer_nor_in_the_customer_visible_projection():
    from src.security import external_contract

    ask, _ = _ask(_result({"results": [_hit(1), _hit(2)], "total": 2, "execution_status": "complete", "retrieval_outcome": "results"}))
    out = await ask(query=QUERY)

    assert "difficulty_filter" not in out
    assert "difficulty_filter" not in external_contract.ALLOWED_KEYS
    visible = external_contract.project(copy.deepcopy(out), tool="ask")
    assert "difficulty_filter" not in visible
    assert "tier_absent" not in repr(visible)
