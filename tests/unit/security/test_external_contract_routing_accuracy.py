"""ETDI-1.0.3332 RED (AC-ETDI-1.0.778; §9 OQ#155 plus OQ#54, ETDI v1.213): the mcp-gateway search tools keep
routing_accuracy on chapter hits.

AC-.778: "every subject classification an agent receives carries the measured routing accuracy of the anchor set that
made it — first-place rate, its exact one-sided 95 percent lower bound, top-3 rate, held-out count plus the known
misfiles (econometrics until v1.5) — from the HTC chapter payload through USS-RS to the mcp-gateway, never a default or
made-up figure". USS-RS .3330/.3331 serve it on a chapter hit's payload from /v1/search/hybrid (the route behind both
semantic_search and hybrid_search). The Admin MCP returns the body whole; the external contract projection
(`external_contract._hybrid_item`, the seed of the client-side service) rebuilds each hit from named fields, so it drops
the field (OQ#125 R6: new fields join the projection before Phase 2). Recorded body: tests/fixtures/uss_responses_oq95.json's
hybrid response, its first hit given the payload USS-RS .3331 serves (the five AC fields; figures from the install
candidate WBS .3317, 196 of 524 held-out chapters first).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import httpx
import pytest

FIXTURE = json.loads((Path(__file__).parents[2] / "fixtures" / "uss_responses_oq95.json").read_text())

ROUTING_ACCURACY = {
    "top1": 0.374, "top1_lower": 0.339, "top3": 0.565, "heldout_n": 524,
    "known_misfiles": [{"subject_area": "econometrics", "books": ["Applied Econometrics", "Econometric Analysis"],
                        "expected_subjects": ["regression-testing", "stochastic-control-state-estimation"],
                        "since": "v1.213"}],
}


# The projected (external) value: each known misfile without its book titles (BEH-11.11 step 3, .3348/.3349).
PROJECTED = {**ROUTING_ACCURACY, "known_misfiles": [{k: v for k, v in m.items() if k != "books"}
                                                    for m in ROUTING_ACCURACY["known_misfiles"]]}


def _hybrid_body() -> dict:
    body = copy.deepcopy(FIXTURE["hybrid"])
    body["results"][0]["payload"]["routing_accuracy"] = copy.deepcopy(ROUTING_ACCURACY)
    return body


def test_a_projected_chapter_hit_keeps_routing_accuracy_unchanged():
    from src.security.external_contract import project

    body = _hybrid_body()
    hit_id = body["results"][0]["id"]
    out = {r["id"]: r for r in project(body, collection="chapters")["results"]}
    got = out[hit_id].get("routing_accuracy")
    assert got == PROJECTED, f"routing_accuracy dropped or changed: {got!r}"


def test_routing_accuracy_is_an_allowed_hybrid_key():
    from src.security.external_contract import ALLOWED_KEYS, HYBRID_VISIBLE_KEYS

    assert "routing_accuracy" in HYBRID_VISIBLE_KEYS
    assert "routing_accuracy" in ALLOWED_KEYS


def test_a_hit_without_routing_accuracy_gets_none_made_up():
    from src.security.external_contract import project

    out = project(copy.deepcopy(FIXTURE["hybrid"]), collection="chapters")["results"]
    assert all("routing_accuracy" not in r for r in out), out


def test_anchor_set_never_crosses_the_projection():
    """Should USS-RS ever send it (include_internal), the anchor set's name is method, not a kept field."""
    from src.security.external_contract import project

    body = _hybrid_body()
    body["results"][0]["payload"]["routing_accuracy"]["anchor_set"] = "curated"
    hit_id = body["results"][0]["id"]
    got = {r["id"]: r for r in project(body, collection="chapters")["results"]}[hit_id].get("routing_accuracy")
    assert got == PROJECTED, f"projection passed the anchor set or dropped the field: {got!r}"


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["semantic_search", "hybrid_search"])
async def test_the_admin_search_tools_return_routing_accuracy_unchanged(tool):
    """The live Admin path (full internal shape) keeps the recorded field on both search tools."""
    import importlib

    from src.core.config import Settings
    from src.security.output_sanitizer import OutputSanitizer
    from src.tool_dispatcher import ToolDispatcher

    body = {**_hybrid_body(), "execution_status": "complete", "retrieval_outcome": "results"}  # AC-ETDI-1.0.495: as USS-RS sends it

    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    dispatcher = ToolDispatcher(Settings())
    dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    handler = importlib.import_module(f"src.tools.{tool}").create_handler(dispatcher, OutputSanitizer())
    result = await handler(query="kalman filter")
    got = result["results"][0]["payload"].get("routing_accuracy")
    assert got == ROUTING_ACCURACY, got
