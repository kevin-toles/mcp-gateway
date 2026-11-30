"""External contract — ETDI-1.0.1688/.1690/.1696 RED (AC-ETDI-1.0.419/.420), BEH-11.11 step 8 (v0.248).

Step 8: "a flat ordered list; each item a neutral id (step 3) plus a content type (`chapter`, `passage`,
`code_example`, `diagram` …) plus the step 3 kept content; … nothing else visible — no score, rank, ring number or ring
grouping, `edge_type` or `path_types`, hybrid score fields, `training_signal`, `bridged_by` or `bridge_concepts`,
`suggested_searches` reason or relevance, nor the score inside `secondary_tags`; the `include_internal` query parameter
retires from the external path; a traverse row is `id`, `label` plus `depth` only".

Responses are tests/fixtures/uss_responses_oq95.json: USS-RS serde shapes filled with real data (oq95 measure on the
BM25-POC vectors, the V005 chapter payload, a V016 diagram point, the hydrate fixture, OQ#83 traverse rows); its
`_filler` lists the few internal fields with no real value, present only so their absence can be asserted.
"""

import copy
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.security.output_sanitizer import OutputSanitizer

FIXTURE = json.loads((Path(__file__).parents[2] / "fixtures" / "uss_responses_oq95.json").read_text())

# Step 8's list, by the field names USS-RS serialises (unified-search-rs @ 1ede7c3, oq95 README §2).
FORBIDDEN = {
    "score", "rank", "rings", "ring_0", "ring_level", "edge_type", "path_types", "provenance_chain",
    "provenance_chains", "cascade_provenance", "tier_widened", "similar_chapters",
    "vector_score", "graph_score", "tier_boost_applied", "term_match_count", "focus_score", "focus_area_applied",
    "domain_filter_adjustment", "similar_chapters_boost", "subject_match", "expansion_terms", "expanded_query",
    "graph_metadata", "tier", "alpha", "retrieval_mode", "area_expansion", "latency_ms",
    "training_signal", "bridged_by", "bridge_concepts", "relevance", "reason", "coverage", "coordinates",
    "score_breakdown", "include_internal",
    # step 3 source identity (the allowlist must not let a citation through either)
    "book_title", "chapter_id", "collection", "metadata", "title", "book_id", "text_id", "author",
}


def _keys(v, out):
    if isinstance(v, dict):
        for k, x in v.items():
            out.add(k)
            _keys(x, out)
    elif isinstance(v, list):
        for x in v:
            _keys(x, out)
    return out


# ── .1688: a ring response becomes a flat ordered list ────────────────────


def test_a_ring_response_becomes_one_flat_ordered_list_with_every_internal_field_absent():
    from src.security.external_contract import ALLOWED_KEYS, project

    ring = FIXTURE["ring"]
    out = project(copy.deepcopy(ring))
    expected_ids = ([ring["ring_0"]["result"]["id"]] + [r["id"] for r in ring["rings"]["2"]]
                    + [ring["diagrams"][0]["id"]])   # Ring 6's result is a Ring 2 chapter: kept once, first place
    assert [r["id"] for r in out["results"]] == expected_ids
    keys = _keys(out, set())
    assert not keys & FORBIDDEN, sorted(keys & FORBIDDEN)
    assert keys <= ALLOWED_KEYS, sorted(keys - ALLOWED_KEYS)


def test_each_ring_item_names_its_content_type_plus_the_step3_kept_content():
    from src.security.external_contract import project

    out = project(copy.deepcopy(FIXTURE["ring"]))
    hit, diagram = out["results"][0], out["results"][-1]
    payload = FIXTURE["ring"]["ring_0"]["result"]
    assert (hit["type"], hit["granularity"], hit["subdomain"], hit["knowledge_function"]) == (
        "chapter", "chapter", payload["subdomain"], payload["knowledge_function"])
    assert hit["secondary_tags"] == [{k: t[k] for k in ("domain", "subdomain", "kf")} for t in payload["secondary_tags"]]
    assert (diagram["type"], diagram["content"]) == ("diagram", FIXTURE["ring"]["diagrams"][0]["payload"]["content"])


def test_suggested_searches_keep_their_concept_only():
    from src.security.external_contract import project

    out = project(copy.deepcopy(FIXTURE["ring"]))
    assert out["suggested_searches"] == [{"concept": "grpc"}]


def test_a_hybrid_response_keeps_order_plus_passage_text_without_scores_or_the_book_title():
    from src.security.external_contract import project

    hybrid = FIXTURE["hybrid"]
    out = project(copy.deepcopy(hybrid), collection="chapters")
    assert [r["id"] for r in out["results"]] == [r["id"] for r in hybrid["results"]]
    first = out["results"][0]
    assert (first["type"], first["content"], first["chapter_title"]) == (
        "chapter", hybrid["results"][0]["payload"]["content"], hybrid["results"][0]["payload"]["chapter_title"])
    assert not _keys(out, set()) & FORBIDDEN


def test_a_hydrate_item_keeps_its_text_plus_chapter_heading_not_its_relevance():
    from src.security.external_contract import project

    item = FIXTURE["hydrate"]["items"][0]
    assert project(copy.deepcopy(FIXTURE["hydrate"])) == {"results": [
        {"id": item["chunk_id"], "type": "reference", "content": item["content"], "chapter_title": item["title"]}]}


# ── .1696: a traverse row is id, label, depth ─────────────────────────────


def test_a_traverse_row_with_path_types_comes_out_as_id_label_depth():
    from src.security.external_contract import project

    nodes = FIXTURE["traverse"]["nodes"]
    assert any(n["path_types"] for n in nodes)
    assert project(copy.deepcopy(FIXTURE["traverse"])) == {
        "results": [{"id": n["id"], "label": n["label"], "depth": n["depth"]} for n in nodes]}


# ── .1690: include_internal never reaches USS-RS ──────────────────────────


def test_include_internal_on_a_request_never_reaches_uss_rs():
    from src.security.external_contract import outbound

    assert outbound({"q": "REST vs gRPC", "include_internal": "true", "scope": "se"}) == {"q": "REST vs gRPC", "scope": "se"}


# ── every external tool: no listed field, nothing outside the allowlist ───

_EXTERNAL_TOOLS = [
    ("uss_ring_search", {"q": FIXTURE["query"]}, "ring"),
    ("semantic_search", {"query": FIXTURE["query"]}, "hybrid"),
    ("hybrid_search", {"query": FIXTURE["query"]}, "hybrid"),
    ("knowledge_search", {"query": FIXTURE["query"]}, "hybrid"),
    ("knowledge_refine", {"query": FIXTURE["query"]}, "hybrid"),
    ("search_in", {"query": FIXTURE["query"]}, "hybrid"),
    ("ask", {"query": FIXTURE["query"]}, "hybrid"),
    ("find_code_pattern", {"query": FIXTURE["query"]}, "hybrid"),
    ("pattern_search", {"query": FIXTURE["query"]}, "hybrid"),
    ("diagram_search", {"query": FIXTURE["query"]}, "hybrid"),
    ("foundation_search", {"query": FIXTURE["query"]}, "hybrid"),
    ("uss_scientific_search", {"query": FIXTURE["query"]}, "hybrid"),
    ("uss_hydrate", {"ids": [FIXTURE["hydrate"]["items"][0]["chunk_id"]]}, "hydrate"),
    ("graph_traverse", {"start_nodes": [FIXTURE["traverse"]["start_node_id"]]}, "traverse"),
    ("uss_graph_traverse", {"start_node": FIXTURE["traverse"]["start_node_id"]}, "traverse"),
]


@pytest.mark.parametrize(("tool", "kwargs", "body"), _EXTERNAL_TOOLS, ids=[t[0] for t in _EXTERNAL_TOOLS])
async def test_no_external_tool_returns_a_listed_field_or_sends_include_internal(tool, kwargs, body):
    import importlib

    from src.security.external_contract import ALLOWED_KEYS

    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(body=copy.deepcopy(FIXTURE[body]), status_code=200))
    handler = importlib.import_module(f"src.tools.{tool}").create_handler(dispatcher, OutputSanitizer())
    out = await handler(**kwargs)
    keys = _keys(out, set())
    assert not keys & FORBIDDEN, sorted(keys & FORBIDDEN)
    assert keys <= ALLOWED_KEYS, sorted(keys - ALLOWED_KEYS)
    for call in dispatcher.dispatch.await_args_list:
        assert "include_internal" not in (call.args[1] if len(call.args) > 1 else call.kwargs.get("payload", {}))


# ── The coarse state is not emitted yet (orchestrator 2026-11-29: "Don't emit "complete" or "nothing" from guesses") ─
# BEH-11.11 step 8 names "the coarse result state of §9 OQ#94 (complete, partial, nothing above the floor)", but no
# value can be computed honestly today: OQ#94 leaves its field name, shape plus partial counting OPEN, USS-RS sends no
# partial signal when a ring times out (§9 OQ#33 (a)), and `USS_RELEVANCE_FLOOR` has no measured value (step 10).
# This pins the absence, so adding the state is a deliberate change that edits this test.

_STATE_NAMES = {"state", "status", "result_state", "coarse_state", "complete", "partial"}


@pytest.mark.parametrize("body", ["ring", "hybrid", "hydrate", "traverse"])
def test_no_external_response_carries_a_coarse_state_yet(body):
    from src.security.external_contract import ALLOWED_KEYS, project

    out = project(copy.deepcopy(FIXTURE[body]), collection="chapters")
    assert not _keys(out, set()) & _STATE_NAMES
    assert not ALLOWED_KEYS & _STATE_NAMES
