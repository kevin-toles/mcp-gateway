"""ask(query, difficulty=…) never answers with an unexplained empty list because the tier is absent (OQ#118 UX
writeup: "every ask(..., difficulty=…) returns no results, in all 220 replays"; bloom_tier_level is null on every
chapter, so the exact payload filter matches nothing).

Behaviour (orchestrator go, 2026-12-01; OQ#118 itself — where the tier comes from, or retiring it — stays open):
1. difficulty set, filtered search empty → one more search, same payload without ``bloom_tier_filter``;
2. every unfiltered candidate lacks a tier → those unfiltered results, marked in the internal part
   ``difficulty_filter: {"requested", "applied": false, "reason": "tier_absent"}``;
3. some candidate has a tier and none matched → the filtered empty answer, ``applied: true``;
4. no difficulty, or a non-empty filtered answer → exactly one upstream call, no marker;
a failed second call is an error, never a 200-empty; the marker is internal: the Client-side projection (the dormant
external contract, Phase 2 seed) never carries it.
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


EMPTY = {"results": [], "total": 0}


# ── case 2: the fallback, only when every unfiltered candidate lacks a tier ───────────────────────────────────────


@pytest.mark.asyncio
async def test_tier_absent_on_every_candidate_returns_the_unfiltered_results_marked_not_applied():
    unfiltered = {"results": [_hit(1), _hit(2, missing=True), _hit(3)], "total": 3}
    ask, dispatcher = _ask(_result(EMPTY), _result(unfiltered))

    out = await ask(query=QUERY, difficulty="beginner")

    first, second = _payloads(dispatcher)
    assert first["bloom_tier_filter"] == [0, 1, 2]
    assert "bloom_tier_filter" not in second
    assert {k: v for k, v in first.items() if k != "bloom_tier_filter"} == second, "same search, filter dropped"
    assert out["results"] == unfiltered["results"]
    assert out["difficulty_filter"] == {"requested": "beginner", "applied": False, "reason": "tier_absent"}


@pytest.mark.asyncio
async def test_one_tiered_candidate_means_no_fallback():
    unfiltered = {"results": [_hit(1), _hit(2, tier=5), _hit(3)], "total": 3}
    ask, dispatcher = _ask(_result(EMPTY), _result(unfiltered))

    out = await ask(query=QUERY, difficulty="beginner")

    assert dispatcher.dispatch.await_count == 2
    assert out["results"] == []
    assert out["difficulty_filter"] == {"requested": "beginner", "applied": True}


# ── case 3: a real exclusion stays empty ──────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_real_exclusion_stays_empty_with_applied_true():
    unfiltered = {"results": [_hit(1, tier=5), _hit(2, tier=6)], "total": 2}
    ask, _ = _ask(_result(EMPTY), _result(unfiltered))

    out = await ask(query=QUERY, difficulty="beginner")

    assert out["results"] == []
    assert out["difficulty_filter"] == {"requested": "beginner", "applied": True}


@pytest.mark.asyncio
async def test_an_empty_unfiltered_search_is_an_honest_empty_with_applied_true():
    ask, _ = _ask(_result(EMPTY), _result(EMPTY))

    out = await ask(query=QUERY, difficulty="advanced")

    assert out["results"] == []
    assert out["difficulty_filter"] == {"requested": "advanced", "applied": True}


# ── case 4: one upstream call, no marker ──────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_no_difficulty_makes_exactly_one_call_and_adds_no_marker():
    body = {"results": [], "total": 0, "execution_status": "complete", "retrieval_outcome": "no_results"}  # AC-ETDI-1.0.495 (v0.366): USS-RS's search bodies carry the two status words
    ask, dispatcher = _ask(_result(body))

    out = await ask(query=QUERY)

    assert dispatcher.dispatch.await_count == 1
    assert "bloom_tier_filter" not in _payloads(dispatcher)[0]
    assert out == body


@pytest.mark.asyncio
async def test_a_non_empty_filtered_answer_makes_exactly_one_call_and_adds_no_marker():
    body = {"results": [_hit(1, tier=2)], "total": 1, "execution_status": "complete", "retrieval_outcome": "results"}  # AC-ETDI-1.0.495 (v0.366): USS-RS's search bodies carry the two status words
    ask, dispatcher = _ask(_result(body))

    out = await ask(query=QUERY, difficulty="beginner")

    assert dispatcher.dispatch.await_count == 1
    assert out == body


# ── a failed second call is an error ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_failed_second_call_fails_the_tool_call():
    ask, _ = _ask(_result(EMPTY), _result({"error": "upstream exploded", "detail": "neo4j"}, status=503))

    with pytest.raises(ToolError, match="unavailable"):
        await ask(query=QUERY, difficulty="beginner")


@pytest.mark.asyncio
async def test_an_unreachable_backend_on_the_second_call_fails_the_tool_call():
    from src.core.errors import BackendUnavailableError

    from src.tools.ask import create_handler

    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(side_effect=[_result(EMPTY), BackendUnavailableError("unified-search-rs", "down")])
    ask = create_handler(dispatcher)

    with pytest.raises(ToolError, match="unavailable"):
        await ask(query=QUERY, difficulty="beginner")


# ── the marker is internal ────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_marker_never_reaches_the_customer_visible_projection():
    from src.security import external_contract

    unfiltered = {"results": [_hit(1), _hit(2)], "total": 2}
    ask, _ = _ask(_result(EMPTY), _result(unfiltered))
    out = await ask(query=QUERY, difficulty="beginner")

    assert "difficulty_filter" in out, "inline on the Admin MCP (full internal shape)"
    assert "difficulty_filter" not in external_contract.ALLOWED_KEYS
    visible = external_contract.project(copy.deepcopy(out), tool="ask")
    assert "difficulty_filter" not in visible
    assert "tier_absent" not in repr(visible)
