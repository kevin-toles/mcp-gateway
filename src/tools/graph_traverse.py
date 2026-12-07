"""graph_traverse tool handler — breadth-first graph traversal via USS-RS /v1/graph/traverse.

Returns one row per distinct node reachable from one start node within max_depth hops (the start excluded): id, label,
depth (shortest) plus path_types, with the returned and total_reached counts — the full internal shape the Admin MCP
Service returns (ETDI v0.275 B1 (a), AC-ETDI-1.0.463; §9 OQ#83 (B)). The route has no MMR or strategy option (USS-RS `GraphTraverseRequest`), so the tool offers none.
"""

from src.models.schemas import GraphTraverseInput
from src.security.output_sanitizer import OutputSanitizer
from src.security import tool_errors
from src.tool_dispatcher import ToolDispatcher

TOOL_NAME = "graph_traverse"


def create_handler(dispatcher: ToolDispatcher, sanitizer: OutputSanitizer):
    """Return an async handler with a typed signature for FastMCP schema generation."""

    @tool_errors.coarse_errors(TOOL_NAME)
    async def graph_traverse(
        start_nodes: list[str],
        relationship_types: list[str] | None = None,
        max_depth: int = 3,
        limit: int = 50,
    ) -> dict:
        """Walk the knowledge graph from one starting node: one row per distinct node reached.

        Each row is {id, label, depth, path_types}; returned plus total_reached count them.

        Args:
            start_nodes: Exactly one node key to start from (the walk has a single start node).
            relationship_types: Relationship types to follow (None = all types).
                Common types: SIMILAR_TO, PREREQUISITE_OF_CHAPTER, NEXT_TEXT_CHAPTER, COVERS.
            max_depth: Maximum BFS hops from start nodes (1-10, default 3).
            limit: Maximum rows (1-500, default 50).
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
                "graph_traverse traverses from exactly one start node; "
                f"got {len(validated.start_nodes)}"
            )
        payload: dict = {
            "start_node_id": validated.start_nodes[0],
            "max_depth": validated.max_depth,
            "limit": validated.limit,
        }
        if validated.relationship_types is not None:
            payload["relationship_types"] = validated.relationship_types
        result = await dispatcher.dispatch(TOOL_NAME, payload)
        return tool_errors.checked(sanitizer.sanitize(result.body), collection=payload.get("collection", ""), status_code=result.status_code, tool=TOOL_NAME)

    return graph_traverse
