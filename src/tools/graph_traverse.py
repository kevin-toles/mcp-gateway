"""graph_traverse tool handler — breadth-first graph traversal via USS-RS /v1/graph/traverse.

Returns one row per distinct node reachable from one start node within max_depth hops (the start excluded): id, label,
depth (shortest) and path_types (the hop types of one shortest path), plus returned and total_reached (ETDI §9 OQ#83
(B)). The route has no MMR or strategy option (USS-RS `GraphTraverseRequest`), so the tool offers none.
"""

from src.models.schemas import GraphTraverseInput
from src.security.output_sanitizer import OutputSanitizer
from src.security import external_contract
from src.tool_dispatcher import ToolDispatcher

TOOL_NAME = "graph_traverse"


def create_handler(dispatcher: ToolDispatcher, sanitizer: OutputSanitizer):
    """Return an async handler with a typed signature for FastMCP schema generation."""

    async def graph_traverse(
        start_nodes: list[str],
        relationship_types: list[str] | None = None,
        max_depth: int = 3,
        limit: int = 50,
    ) -> dict:
        """Walk the Neo4j knowledge graph from one starting node: one row per distinct node reached.

        Each row is {id, label, depth, path_types}; the response also states returned and total_reached.

        Args:
            start_nodes: Exactly one Neo4j node key to start BFS from (e.g. a chapter_id); USS-RS traverses
                from a single start node.
            relationship_types: Relationship types to follow (None = all types).
                Common types: SIMILAR_TO, REQUIRES, RELATED_TO, IMPLEMENTS.
            max_depth: Maximum BFS hops from start nodes (1-10, default 3).
            limit: Maximum nodes returned (1-500, default 50).
        """
        validated = GraphTraverseInput(
            start_nodes=start_nodes,
            relationship_types=relationship_types,
            max_depth=max_depth,
            limit=limit,
        )
        # USS-RS POST /v1/graph/traverse (`GraphTraverseRequest`, graph.rs:87-97) reads only start_node_id,
        # relationship_types, max_depth plus limit, from one start node; any other name is a 422 or silently ignored.
        if len(validated.start_nodes) != 1:
            raise ValueError(
                "graph_traverse traverses from exactly one start node (USS-RS /v1/graph/traverse start_node_id); "
                f"got {len(validated.start_nodes)}"
            )
        payload: dict = {
            "start_node_id": validated.start_nodes[0],
            "max_depth": validated.max_depth,
            "limit": validated.limit,
        }
        if validated.relationship_types is not None:
            payload["relationship_types"] = validated.relationship_types
        result = await dispatcher.dispatch(TOOL_NAME, external_contract.outbound(payload))
        return external_contract.project(sanitizer.sanitize(result.body), collection=payload.get("collection", ""))

    return graph_traverse
