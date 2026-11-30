"""ETDI §9 OQ#69 (d) plus §9 OQ#83 (B) (user decisions 2026-11-28, relayed by the orchestrator).

OQ#69 (d): Ring 4 (cross-collection) retires; agents get code and diagrams beside a ring search through the route's
`include_code_chunks` / `include_diagrams` (USS-RS `RingSearchParams`, GET /v1/search/rings query booleans), so the
tool offers both and its description says so, never a cross-collection ring.
OQ#83 (B): /v1/graph/traverse returns one row per distinct node (start excluded) with id, label, depth plus path_types,
and states rows returned plus total distinct nodes reached; the traverse descriptions say that, not "all reachable
nodes and edges", BFS/MMR or several start nodes.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import yaml

from src.core.config import Settings
from src.security.output_sanitizer import OutputSanitizer
from src.tool_dispatcher import ToolDispatcher

ROOT = Path(__file__).resolve().parents[3]


def _tool(name: str) -> dict:
    tools = yaml.safe_load((ROOT / "config" / "tools.yaml").read_text())["tools"]
    [tool] = [t for t in tools if t["name"] == name]
    return tool


def _ring_handler(captured: dict):
    from src.tools.uss_ring_search import create_handler

    def mock(request: httpx.Request) -> httpx.Response:
        captured["params"] = dict(request.url.params)
        return httpx.Response(200, json={"ring_0": {}, "rings": {}})

    dispatcher = ToolDispatcher(Settings())
    dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(mock))
    return create_handler(dispatcher, OutputSanitizer())


@pytest.mark.asyncio
async def test_ring_search_forwards_include_code_chunks_and_include_diagrams():
    captured: dict = {}
    await _ring_handler(captured)(q="fencing tokens to prevent split brain", include_code_chunks=True, include_diagrams=True)
    assert (captured["params"]["include_code_chunks"], captured["params"]["include_diagrams"]) == ("true", "true")


@pytest.mark.asyncio
async def test_ring_search_omits_both_flags_by_default():
    captured: dict = {}
    await _ring_handler(captured)(q="circuit breaker")
    assert "include_code_chunks" not in captured["params"] and "include_diagrams" not in captured["params"]


def test_ring_search_description_names_the_code_and_diagram_flags_not_a_cross_collection_ring():
    tool = _tool("uss_ring_search")
    text = tool["description"] + " " + tool["when_to_use"]
    assert "cross-collection" not in text.lower() and "Rings 1–5" not in text, text
    assert "include_code_chunks" in text and "include_diagrams" in text, text
    source = (ROOT / "src" / "tools" / "uss_ring_search.py").read_text()
    assert "include_code_chunks" in source and "include_diagrams" in source and "cross-collection" not in source.lower()


@pytest.mark.parametrize("name", ["graph_traverse", "uss_graph_traverse"])
def test_traverse_descriptions_say_one_row_per_distinct_node(name):
    tool = _tool(name)
    text = tool["description"] + " " + tool["when_to_use"]
    for stale in ("MMR", "nodes and edges", "one or more starting nodes", "PENDING"):
        assert stale not in text, f"{name}: {stale!r} in {text}"
    for fact in ("distinct node", "id, label", "depth"):
        assert fact in text, f"{name}: {fact!r} missing from {text}"


# ETDI-1.0.1694 (AC-ETDI-1.0.420) — BEH-11.11 step 8 (v0.248): "a traverse row is `id`, `label` plus `depth` only
# (§9 OQ#83, re-decided v0.248, §5.1.8)"; "nothing else visible". The external rows carry no path_types, and the
# response no returned/total_reached counts, so neither the tool descriptions nor the tools' docstrings promise them.
@pytest.mark.parametrize("name", ["graph_traverse", "uss_graph_traverse"])
def test_traverse_descriptions_promise_id_label_depth_only(name):
    tool = _tool(name)
    text = tool["description"] + " " + tool["when_to_use"]
    source = (ROOT / "src" / "tools" / f"{name}.py").read_text()
    for gone in ("path_types", "total_reached", "returned"):
        assert gone not in text, f"{name} description: {gone!r} in {text}"
        assert gone not in source, f"{name}.py still names {gone!r}"


def test_the_uss_graph_traverse_module_doc_is_not_pending():   # ETDI-1.0.1659 (AC-.409)
    head = (ROOT / "src" / "tools" / "uss_graph_traverse.py").read_text().split('"""')[1]
    assert "PENDING" not in head and "distinct node" in head, head


# ETDI-1.0.1726 (AC-ETDI-1.0.429) — BEH-11.11 step 8 (v0.252): "each tool's description states the flat contract
# (v0.252, a bug fix: `uss_ring_search` still describes ring grouping)"; the external list carries "no score, rank,
# ring number or ring grouping, … `bridged_by` or `bridge_concepts`".
def test_the_ring_search_description_states_the_flat_list_without_rings_or_sections():
    import re

    tool = _tool("uss_ring_search")
    text = tool["description"] + " " + tool["when_to_use"]
    source = (ROOT / "src" / "tools" / "uss_ring_search.py").read_text()
    for where, body in (("description", text), ("uss_ring_search.py", source)):
        assert not re.search(r"\bRings? \d", body), f"{where} names ring numbers"
        for grouping in ("per-ring", "RingSearchResponse", "section", "cascade metadata", "concept that connects",
                         "PENDING", ":8089"):
            assert grouping not in body, f"{where}: {grouping!r}"
    assert "one flat list" in text, text
