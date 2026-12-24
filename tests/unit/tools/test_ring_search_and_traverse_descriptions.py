"""ETDI §9 OQ#69 (d) plus §9 OQ#83 (B) (user decisions 2026-11-28, relayed by the orchestrator).

OQ#69 (d): Ring 4 (cross-collection) retires; agents get code and diagrams beside a ring search through the route's
`include_code_chunks` / `include_diagrams` (USS-RS `RingSearchParams`, GET /v1/search/rings query booleans), so the
tool offers both and its description says so, never a cross-collection ring.
OQ#83 (B): /v1/graph/traverse returns one row per distinct node (start excluded) with id, label, depth plus path_types,
and states rows returned plus total distinct nodes reached; the traverse descriptions say that, not "all reachable
nodes and edges", BFS/MMR or several start nodes.
"""

from __future__ import annotations

import re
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
        return httpx.Response(200, json={"ring_0": {}, "rings": {}, "execution_status": "complete", "retrieval_outcome": "no_results"})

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


# ETDI-1.0.1826 (AC-ETDI-1.0.463, v0.278): restated from ETDI-1.0.1694 (AC-.420, "a traverse row is `id`, `label` plus
# `depth` only"), which is now Phase 2 Client-side wording. The Admin MCP Service returns the full internal shape (v0.275,
# B1 (a)), so the traverse descriptions name what it returns — each row's id, label, depth plus path_types (the
# relationship types along its route), plus the returned and total_reached counts — and never promise "only".
@pytest.mark.parametrize("name", ["graph_traverse", "uss_graph_traverse"])
def test_traverse_descriptions_name_the_admin_rows_routes_and_counts(name):
    tool = _tool(name)
    text = tool["description"] + " " + tool["when_to_use"]
    source = (ROOT / "src" / "tools" / f"{name}.py").read_text()
    for flat in ("one flat list", "id, label, depth only", "id, label plus depth only", "the external row"):
        assert flat not in text, f"{name} description: {flat!r}"
        assert flat not in source, f"{name}.py: {flat!r}"
    for field in ("path_types", "returned", "total_reached"):
        assert field in text, f"{name} description lacks {field!r}: {text}"


def test_the_uss_graph_traverse_module_doc_is_not_pending():   # ETDI-1.0.1659 (AC-.409)
    head = (ROOT / "src" / "tools" / "uss_graph_traverse.py").read_text().split('"""')[1]
    assert "PENDING" not in head and "distinct node" in head, head


# ETDI-1.0.1826 (AC-ETDI-1.0.463, v0.278): restated from ETDI-1.0.1726 (AC-.429, "each tool's description states the flat
# contract"), which is now Phase 2 Client-side wording. The Admin MCP Service returns the full ring response (v0.275, B1
# (a)), so the description names it — the best match (ring_0), the rings by level, each item's score, ring_level plus
# edge_type — and never says "one flat list".
def test_the_ring_search_description_names_the_admin_rings_and_scores():
    tool = _tool("uss_ring_search")
    text = tool["description"] + " " + tool["when_to_use"]
    source = (ROOT / "src" / "tools" / "uss_ring_search.py").read_text()
    for where, body in (("description", text), ("uss_ring_search.py", source)):
        for stale in ("one flat list", "id, label, depth only", "PENDING", ":8089"):
            assert stale not in body, f"{where}: {stale!r}"
    for field in ("ring_0", "rings", "score", "ring_level", "edge_type"):
        assert field in text, f"uss_ring_search description lacks {field!r}: {text}"


# ETDI-1.0.1732 (AC-ETDI-1.0.432, v0.255) — BEH-11.11 step 8: the external contract names no implementation detail; no
# external tool description may name a Qdrant collection or give a chapter_id example. Checked on what an agent lists
# over MCP: each tool's description plus its input-schema descriptions. "chapters"/"passages" are plain words and
# external content types (step 8), so the identifiers checked are the underscore collection names plus the id keys.
# knowledge_refine's `collection` parameter takes collection names as its values — an API, not a description — and is
# the one named exception (reported to f-5).
_COLLECTION_IDS = re.compile(
    r"\b(code_chunks|textbook_code|pattern_instances|code_good_patterns|code_bad_patterns|ascii_diagrams|"
    r"foundation_chapters|scientific_chapters|repo_concepts|code_textbook_bridge|chapter_id|book_id)\b")
_EXTERNAL = ("ask search_in semantic_search hybrid_search knowledge_search knowledge_refine find_code_pattern "
             "pattern_search diagram_search uss_ring_search graph_traverse "
             "uss_graph_traverse uss_hydrate").split()


@pytest.mark.asyncio
async def test_no_external_tool_description_names_a_collection_or_a_chapter_id():
    from unittest.mock import AsyncMock

    from fastmcp import Client

    from src.security.output_sanitizer import OutputSanitizer
    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    server = create_mcp_server(ToolRegistry(ROOT / "config" / "tools.yaml"), AsyncMock(), OutputSanitizer())
    found = {}
    async with Client(server) as client:
        for tool in await client.list_tools():
            if tool.name not in _EXTERNAL:
                continue
            texts = [tool.description or ""] + [
                p.get("description", "") for name, p in tool.inputSchema.get("properties", {}).items()
                if (tool.name, name) != ("knowledge_refine", "collection")]
            hits = sorted({m for t in texts for m in _COLLECTION_IDS.findall(t)})
            if hits:
                found[tool.name] = hits
    assert not found, found


# ETDI-1.0.1736 (AC-ETDI-1.0.434, v0.256) — no external tool description or input-schema description may name a
# service, store, model, port or route ("unified-search-rs (:8081)", "Qdrant", "CLIP cross-modal encoding (512-dim)",
# "/v1/search/hybrid" and the like). knowledge_refine's `collection` values stay an open part of §9 OQ#101.
_IMPLEMENTATION = re.compile(
    r"unified-search(-rs)?|\bUSS(-RS)?\b|Qdrant|Neo4j|Redis|\bCLIP\b|nomic|SBERT|MiniLM|\bHNSW\b|\bRust\b|"
    r"localhost|:\d{4}\b|/v1/[\w/]*|\b\d{3,4}-dim\b|cross-modal|\bCRE\b|\bVRE\b", re.I)


@pytest.mark.asyncio
async def test_no_external_tool_description_names_a_service_store_model_port_or_route():
    from unittest.mock import AsyncMock

    from fastmcp import Client

    from src.security.output_sanitizer import OutputSanitizer
    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    server = create_mcp_server(ToolRegistry(ROOT / "config" / "tools.yaml"), AsyncMock(), OutputSanitizer())
    found = {}
    async with Client(server) as client:
        for tool in await client.list_tools():
            if tool.name not in _EXTERNAL:
                continue
            texts = [tool.description or ""] + [
                p.get("description", "") for name, p in tool.inputSchema.get("properties", {}).items()
                if (tool.name, name) != ("knowledge_refine", "collection")]
            hits = sorted({m.group(0) for t in texts for m in _IMPLEMENTATION.finditer(t)})
            if hits:
                found[tool.name] = hits
    assert not found, found


# ETDI-1.0.1780 (AC-ETDI-1.0.449, v0.264): the graph_traverse description names only relationship types the graph holds.
# Measured live 2026-11-29 (notes oq108-validation-errors-2026-11-29): it recommended REQUIRES, RELATED_TO plus IMPLEMENTS,
# and USS-RS refused all three (graph.rs `SEEDED_RELATIONSHIP_TYPES`, read here through POC_ROOT — a deliberate skip
# when absent). Checked on what an agent lists over MCP, plus the input model's own field description.
def _seeded_relationship_types() -> set[str]:
    import os

    graph_rs = Path(os.environ.get("POC_ROOT", ROOT.parent)) / "unified-search-rs" / "uss-server" / "src" / "routes" / "graph.rs"
    if not graph_rs.exists():
        pytest.skip(f"{graph_rs} not present")
    block = graph_rs.read_text().split("pub const SEEDED_RELATIONSHIP_TYPES")[1].split("];")[0]
    return set(re.findall(r'"([A-Z_]+)"', block))


@pytest.mark.asyncio
async def test_the_graph_traverse_description_names_only_seeded_relationship_types():
    from unittest.mock import AsyncMock

    from fastmcp import Client

    from src.models.schemas import GraphTraverseInput
    from src.security.output_sanitizer import OutputSanitizer
    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    seeded = _seeded_relationship_types()
    server = create_mcp_server(ToolRegistry(ROOT / "config" / "tools.yaml"), AsyncMock(), OutputSanitizer())
    async with Client(server) as client:
        [tool] = [t for t in await client.list_tools() if t.name == "graph_traverse"]
    texts = [tool.description or ""] + [p.get("description", "") for p in tool.inputSchema.get("properties", {}).values()]
    texts.append(GraphTraverseInput.model_fields["relationship_types"].description or "")
    named = {m for t in texts for m in re.findall(r"\b[A-Z]{2,}(?:_[A-Z]+)+\b|\b(?:REQUIRES|IMPLEMENTS)\b", t)}
    assert named and not named - seeded, sorted(named - seeded)


# ETDI-1.0.1868 (AC-ETDI-1.0.472, v0.296): `mmr_strategy` is retired (user decision OQ#111 (b), 2026-11-30) — USS-RS refuses
# it with 400 (764bf7e) because MMR is always real cosine — so uss_ring_search neither offers nor forwards it.
@pytest.mark.asyncio
async def test_uss_ring_search_offers_and_forwards_no_mmr_strategy():
    from unittest.mock import AsyncMock

    from fastmcp import Client

    from src.models import schemas
    from src.security.output_sanitizer import OutputSanitizer
    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    server = create_mcp_server(ToolRegistry(ROOT / "config" / "tools.yaml"), AsyncMock(), OutputSanitizer())
    async with Client(server) as client:
        [tool] = [t for t in await client.list_tools() if t.name == "uss_ring_search"]
    assert "mmr_strategy" not in tool.inputSchema.get("properties", {}), tool.inputSchema
    ring_models = [m for n, m in vars(schemas).items() if "Ring" in n and isinstance(m, type) and hasattr(m, "model_fields")]
    assert ring_models and all("mmr_strategy" not in m.model_fields for m in ring_models), ring_models
    captured: dict = {}
    await _ring_handler(captured)(q="fencing tokens to prevent split brain")
    assert "mmr_strategy" not in captured["params"], captured
