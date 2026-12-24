"""ETDI-1.0.2112 RED (AC-ETDI-1.0.495, OQ#94, design v0.366): every search response carries two required top-level
words, ``execution_status`` ("complete" | "partial") and ``retrieval_outcome`` ("results" | "no_results").

Scope: the 10 search tools (graph_traverse and uss_hydrate are not searches; foundation_search and
uss_scientific_search are retired, AC-ETDI-1.0.501, v0.370). Which collection failed stays internal (CANON): only the
two words are visible.

Gateway rules (orchestrator go, 2026-12-02):
- both words present and valid → passed through unchanged;
- a word outside the set, or only one of the two fields → a backend contract violation: ``internal_error`` to the
  agent, the raw value in the audit log only;
- both fields missing → ``internal_error`` too, no marker (ETDI-1.0.2118, v0.368: strict once USS-RS ships the fields —
  .2108/.2109 20782a0/e9cf7c3 are live); earlier TRANSITIONAL: passed through marked ``missing_from_backend``;
- the gateway never derives either word.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastmcp.exceptions import ToolError
from pydantic import ValidationError

SEARCH_CALLS = [
    ("ask", {"query": "fencing tokens"}),
    ("search_in", {"query": "fencing tokens"}),
    ("semantic_search", {"query": "fencing tokens"}),
    ("hybrid_search", {"query": "fencing tokens"}),
    ("knowledge_search", {"query": "fencing tokens"}),
    ("knowledge_refine", {"query": "fencing tokens"}),
    ("find_code_pattern", {"query": "retry with backoff"}),
    ("pattern_search", {"query": "circuit breaker"}),
    ("diagram_search", {"query": "event sourcing"}),
    ("uss_ring_search", {"q": "fencing tokens"}),
]
NOT_SEARCH_CALLS = [
    ("graph_traverse", {"start_nodes": ["n1"]}),
    ("uss_hydrate", {"ids": ["passages_abc"], "retrieval_session_id": "s1"}),
]
HITS = [{"id": "ch-1", "score": 0.9, "payload": {"chapter_title": "Leases", "bloom_tier_level": 2}}]
VALID = {"execution_status": "complete", "retrieval_outcome": "results"}


@pytest.fixture(autouse=True)
def audit_path(tmp_path, monkeypatch):
    """No test writes the live logs/audit.jsonl."""
    from src.security import tool_errors

    path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(path))
    return path


def _entries(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _call(tool: str, body: dict):
    import importlib

    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(body=copy.deepcopy(body), status_code=200, elapsed_ms=1.0))
    return importlib.import_module(f"src.tools.{tool}").create_handler(dispatcher, MagicMock(sanitize=lambda b: b))


def _body(**words) -> dict:
    return {"results": copy.deepcopy(HITS), "total": 1, **words}


# ── the shared schema ─────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("status", ["complete", "partial"])
@pytest.mark.parametrize("outcome", ["results", "no_results"])
def test_the_schema_accepts_the_four_combinations(status, outcome):
    from src.models.schemas import SearchStatus

    assert SearchStatus(execution_status=status, retrieval_outcome=outcome).model_dump() == {
        "execution_status": status, "retrieval_outcome": outcome}


@pytest.mark.parametrize("data", [
    {"retrieval_outcome": "results"},
    {"execution_status": "complete"},
    {},
    {"execution_status": "degraded", "retrieval_outcome": "results"},
    {"execution_status": "complete", "retrieval_outcome": "some"},
    {"execution_status": None, "retrieval_outcome": "results"},
])
def test_the_schema_refuses_a_missing_field_or_another_value(data):
    from src.models.schemas import SearchStatus

    with pytest.raises(ValidationError):
        SearchStatus(**data)


# ── valid words pass through ──────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("tool,args", SEARCH_CALLS)
@pytest.mark.parametrize("words", [VALID, {"execution_status": "partial", "retrieval_outcome": "no_results"}])
async def test_valid_words_pass_through_unchanged(tool, args, words, audit_path):
    body = _body(**words)
    out = await _call(tool, body)(**args)

    assert out["execution_status"] == words["execution_status"]
    assert out["retrieval_outcome"] == words["retrieval_outcome"]
    assert "status_contract" not in out
    assert not any(e.get("error_code") for e in _entries(audit_path))


# ── a contract violation ──────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("tool,args", SEARCH_CALLS)
@pytest.mark.parametrize("words", [
    {"execution_status": "degraded", "retrieval_outcome": "results"},
    {"execution_status": "complete", "retrieval_outcome": "maybe"},
    {"execution_status": "complete"},
    {"retrieval_outcome": "no_results"},
])
async def test_an_invalid_word_or_a_lone_field_is_internal_error_with_the_raw_value_audited(tool, args, words,
                                                                                         audit_path):
    with pytest.raises(ToolError) as caught:
        await _call(tool, _body(**words))(**args)

    assert str(caught.value) == "internal_error", "nothing of the raw value reaches the agent"
    detail = " ".join(e.get("error_detail") or "" for e in _entries(audit_path))
    for value in words.values():
        assert value in detail, "the raw value is in the audit log"


# ── strict: both fields missing (ETDI-1.0.2118, v0.368) ───────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("tool,args", SEARCH_CALLS)
async def test_both_fields_missing_is_internal_error_with_no_marker(tool, args, audit_path):
    """ETDI-1.0.2118 RED: a USS-RS search response with both status fields missing is a backend contract violation —
    internal_error to the agent, no status_contract marker, the gap audited; the gateway never derives a word."""
    with pytest.raises(ToolError) as caught:
        await _call(tool, _body())(**args)

    assert str(caught.value) == "internal_error"
    entries = _entries(audit_path)
    assert any(e.get("error_code") == "internal_error" and tool in e.get("tool", "") for e in entries)
    assert not any(e.get("error_code") == "status_contract_missing" for e in entries), "no transitional entry"


def test_the_transitional_marker_is_gone():
    from src.security import tool_errors

    assert not hasattr(tool_errors, "_audit_contract_gap")
    assert "missing_from_backend" not in pathlib_text("src/security/tool_errors.py")


def pathlib_text(rel: str) -> str:
    return (Path(__file__).resolve().parents[2] / rel).read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize("tool,args", NOT_SEARCH_CALLS)
async def test_traverse_and_hydrate_are_not_held_to_the_search_contract(tool, args, audit_path):
    body = {"nodes": [{"id": "n1"}], "items": [{"id": "passages_abc"}]}
    out = await _call(tool, body)(**args)

    assert "status_contract" not in out
    assert not _entries(audit_path)


# ── visibility ────────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_client_side_projection_shows_the_two_words_and_never_the_marker():
    from src.security import external_contract

    visible = external_contract.project({**_body(**VALID), "status_contract": "missing_from_backend"})
    assert visible["execution_status"] == "complete" and visible["retrieval_outcome"] == "results"
    assert "status_contract" not in visible
    assert {"execution_status", "retrieval_outcome"} <= external_contract.ALLOWED_KEYS
    assert "status_contract" not in external_contract.ALLOWED_KEYS
