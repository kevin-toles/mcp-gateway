"""ETDI-1.0.3348 RED (AC-ETDI-1.0.778; BEH-11.11 step 3; f-5 v1.215): a projected chapter hit's known misfiles name no
book.

Found verifying .3333: external_contract `_item` copies each known_misfiles entry whole, so its `books` (book titles)
reach the external caller. BEH-11.11 step 3 removes book titles from external results (the rule that drops a hit's book
`title`), so the external projection keeps each entry to subject_area, expected_subjects plus since; the Admin tools
(full internal shape) keep the whole entry. Recorded body: tests/fixtures/uss_responses_oq95.json's hybrid response, its
first hit given the routing_accuracy USS-RS .3331 serves.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import httpx
import pytest

FIXTURE = json.loads((Path(__file__).parents[2] / "fixtures" / "uss_responses_oq95.json").read_text())
ENTRY = {"subject_area": "econometrics", "books": ["Applied Econometrics", "Econometric Analysis"],
         "expected_subjects": ["regression-testing", "stochastic-control-state-estimation"], "since": "v1.213"}
ROUTING_ACCURACY = {"top1": 0.374, "top1_lower": 0.339, "top3": 0.565, "heldout_n": 524, "known_misfiles": [ENTRY]}


def _hybrid_body() -> dict:
    body = copy.deepcopy(FIXTURE["hybrid"])
    body["results"][0]["payload"]["routing_accuracy"] = copy.deepcopy(ROUTING_ACCURACY)
    return body


def test_a_projected_known_misfile_names_no_book():
    from src.security.external_contract import project

    body = _hybrid_body()
    hit_id = body["results"][0]["id"]
    hit = {r["id"]: r for r in project(body, collection="chapters")["results"]}[hit_id]
    got = hit["routing_accuracy"]["known_misfiles"]
    want = [{"subject_area": "econometrics",
             "expected_subjects": ["regression-testing", "stochastic-control-state-estimation"], "since": "v1.213"}]
    assert got == want, f"projected known_misfiles: {got!r}"


def test_no_projected_value_carries_a_misfile_book_title():
    from src.security.external_contract import project

    text = json.dumps(project(_hybrid_body(), collection="chapters"))
    leaked = [t for t in ENTRY["books"] if t in text]
    assert leaked == [], f"book titles reached the external result: {leaked}"


@pytest.mark.asyncio
async def test_the_admin_path_keeps_the_whole_entry():
    from src.core.config import Settings
    from src.security.output_sanitizer import OutputSanitizer
    from src.tool_dispatcher import ToolDispatcher
    from src.tools.semantic_search import create_handler

    body = {**_hybrid_body(), "execution_status": "complete", "retrieval_outcome": "results"}  # AC-ETDI-1.0.495: as USS-RS sends it
    dispatcher = ToolDispatcher(Settings())
    dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body)))
    result = await create_handler(dispatcher, OutputSanitizer())(query="kalman filter")
    assert result["results"][0]["payload"]["routing_accuracy"]["known_misfiles"] == [ENTRY]
