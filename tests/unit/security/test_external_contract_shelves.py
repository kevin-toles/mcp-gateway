"""ETDI-1.0.3246 RED (AC-ETDI-1.0.769; BEH-11.08 steps 4a/4b, ETDI v1.077/v1.084): the ring-search projection keeps both
shelves.

Since USS-RS .3157/.3158 a ring response carries `ring_0_other_shelf` (under the default `all`, the other shelf's Ring 0
hit, beside `ring_0`, the higher-scoring shelf's) plus `shelf` ("software" / "theory") on every result. The Admin MCP
returns the body whole, but the external contract projection (`external_contract._ring` / `_item`) plus audit's
empty-body check read only ring_0 plus rings, so they drop the other shelf's hit plus the label (OQ#125 R6: new fields
join the projection before Phase 2). Fixture bodies only: tests/fixtures/uss_responses_oq95.json's ring response, its
results labelled, plus an other-shelf hit built from its Ring 0 hit under a new id.
"""

import copy
import json
from pathlib import Path

FIXTURE = json.loads((Path(__file__).parents[2] / "fixtures" / "uss_responses_oq95.json").read_text())
OTHER_ID = "other-shelf-hit-3246"


def _two_shelf_body() -> dict:
    body = copy.deepcopy(FIXTURE["ring"])
    body["ring_0"]["result"]["shelf"] = "theory"
    for results in body["rings"].values():
        for r in results:
            r["shelf"] = "software"
    other = copy.deepcopy(FIXTURE["ring"]["ring_0"])
    other["result"]["id"] = OTHER_ID
    other["result"]["shelf"] = "software"
    other.pop("best_passage", None)
    other.pop("book", None)
    body["ring_0_other_shelf"] = other
    return body


def test_the_other_shelf_hit_follows_ring_0_in_the_projected_list():
    from src.security.external_contract import project

    body = _two_shelf_body()
    ids = [r["id"] for r in project(copy.deepcopy(body))["results"]]
    ring0 = body["ring_0"]
    head = [ring0[k]["id"] for k in ("result", "best_passage", "book") if isinstance(ring0.get(k), dict)]
    assert OTHER_ID in ids, f"the other shelf's hit was dropped: {ids}"
    assert ids[: len(head) + 1] == head + [OTHER_ID], ids


def test_every_projected_ring_item_keeps_its_shelf_and_shelf_is_an_allowed_key():
    from src.security.external_contract import ALLOWED_KEYS, project

    out = project(_two_shelf_body())["results"]
    by_id = {r["id"]: r for r in out}
    assert by_id[FIXTURE["ring"]["ring_0"]["result"]["id"]].get("shelf") == "theory", out[0]
    assert by_id[OTHER_ID].get("shelf") == "software", by_id[OTHER_ID]
    ring_ids = {r["id"] for results in FIXTURE["ring"]["rings"].values() for r in results}
    for r in out:
        if r["id"] in ring_ids and r["id"] != FIXTURE["ring"]["ring_0"]["result"]["id"]:
            assert r.get("shelf") == "software", r
    assert "shelf" in ALLOWED_KEYS


def test_a_hybrid_item_still_carries_no_shelf_key():
    from src.security.external_contract import HYBRID_VISIBLE_KEYS

    assert "shelf" not in HYBRID_VISIBLE_KEYS, "hybrid search has no shelves (AC-.769 is ring search only)"


def test_a_body_whose_only_hit_is_the_other_shelfs_is_not_empty():
    from src.security.audit import is_empty_result

    other = copy.deepcopy(FIXTURE["ring"]["ring_0"])
    assert not is_empty_result({"ring_0": None, "rings": {}, "ring_0_other_shelf": other})
    assert is_empty_result({"ring_0": None, "rings": {}})
