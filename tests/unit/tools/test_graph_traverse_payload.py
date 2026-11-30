"""graph_traverse / uss_graph_traverse payload contract against USS-RS POST /v1/graph/traverse.

USS-RS `uss-server/src/routes/graph.rs:87-97` `GraphTraverseRequest` is `{start_node_id: String (required),
relationship_types: Vec<String> (default []), max_depth: Option<u32>, limit: Option<u32>}`; ETDI design §5.1.8 legend
(v0.173/v0.176): the route takes the seeded keys plus the 30 seeded relationship types. Both tools sent the start node
under another name (`start_nodes`, `start_node`), so every call was a 422 `missing field start_node_id` and no agent
could reach the route. A payload may carry only fields the route reads, under the route's names.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.tools import graph_traverse, uss_graph_traverse

# The route's request fields (graph.rs:87-97).
ROUTE_FIELDS = {"start_node_id", "relationship_types", "max_depth", "limit"}
# A real fresh-run chapter key (V007 `chapter_id`, `<book stem>:ch<n>`).
CHAPTER = "OAuth 2 in Action:ch19"


def _dispatcher():
    d = MagicMock()
    result = MagicMock()
    result.body = {"start_node_id": CHAPTER, "nodes": [], "total": 0}
    result.status_code = 200   # a DispatchResult always carries its HTTP status
    d.dispatch = AsyncMock(return_value=result)
    return d


def _handler(module, dispatcher):
    sanitizer = MagicMock()
    sanitizer.sanitize.side_effect = lambda body: body
    return module.create_handler(dispatcher, sanitizer)


@pytest.mark.asyncio
async def test_graph_traverse_sends_the_start_node_as_start_node_id():
    d = _dispatcher()
    await _handler(graph_traverse, d)(start_nodes=[CHAPTER], relationship_types=["SIMILAR_TO"], max_depth=2, limit=20)
    payload = d.dispatch.call_args.args[1]
    assert payload == {"start_node_id": CHAPTER, "relationship_types": ["SIMILAR_TO"], "max_depth": 2, "limit": 20}


@pytest.mark.asyncio
async def test_graph_traverse_payload_carries_only_route_fields():
    d = _dispatcher()
    await _handler(graph_traverse, d)(start_nodes=[CHAPTER])
    payload = d.dispatch.call_args.args[1]
    assert set(payload) <= ROUTE_FIELDS, f"fields the route does not read: {set(payload) - ROUTE_FIELDS}"
    assert payload["start_node_id"] == CHAPTER


@pytest.mark.asyncio
async def test_graph_traverse_refuses_more_than_one_start_node_before_dispatch():
    # the route traverses from one start node; a second would be silently dropped
    d = _dispatcher()
    with pytest.raises(ValueError):
        await _handler(graph_traverse, d)(start_nodes=[CHAPTER, "OAuth 2 in Action:ch20"])
    d.dispatch.assert_not_called()


@pytest.mark.asyncio
async def test_uss_graph_traverse_sends_start_node_id_and_limit():
    d = _dispatcher()
    await _handler(uss_graph_traverse, d)(start_node=CHAPTER, max_depth=2, top_k=5)
    payload = d.dispatch.call_args.args[1]
    assert set(payload) <= ROUTE_FIELDS, f"fields the route does not read: {set(payload) - ROUTE_FIELDS}"
    assert (payload["start_node_id"], payload["max_depth"], payload["limit"]) == (CHAPTER, 2, 5)


# FastMCP builds each tool's schema from the handler's signature, so a parameter there is offered to agents. Every
# offered parameter must reach a field the route reads (`start_nodes`/`start_node` → start_node_id, `top_k` → limit);
# the route has no MMR or strategy field (graph.rs:87-97), so mmr_enabled, mmr_lambda plus strategy did nothing.
ADVERTISED_TO_ROUTE = {
    graph_traverse: {"start_nodes": "start_node_id", "relationship_types": "relationship_types",
                     "max_depth": "max_depth", "limit": "limit"},
    uss_graph_traverse: {"start_node": "start_node_id", "max_depth": "max_depth", "top_k": "limit"},
}


@pytest.mark.parametrize("module", list(ADVERTISED_TO_ROUTE), ids=lambda m: m.TOOL_NAME)
def test_every_advertised_parameter_reaches_a_route_field(module):
    import inspect
    params = set(inspect.signature(_handler(module, _dispatcher())).parameters)
    assert params == set(ADVERTISED_TO_ROUTE[module]), f"offered but not read by the route: {params - set(ADVERTISED_TO_ROUTE[module])}"
    assert set(ADVERTISED_TO_ROUTE[module].values()) <= ROUTE_FIELDS


def test_the_graph_traverse_input_schema_has_no_mmr_fields():
    from src.models.schemas import GraphTraverseInput, USSGraphTraverseInput
    assert not {"mmr_enabled", "mmr_lambda"} & set(GraphTraverseInput.model_fields)
    assert "strategy" not in USSGraphTraverseInput.model_fields
