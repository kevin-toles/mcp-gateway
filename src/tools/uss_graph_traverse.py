"""uss_graph_traverse — unified-search-rs :8089 [PENDING: graph API endpoint needed]."""
from src.security.output_sanitizer import OutputSanitizer
from src.tool_dispatcher import ToolDispatcher

TOOL_NAME = "uss_graph_traverse"

def create_handler(dispatcher: ToolDispatcher, sanitizer: OutputSanitizer):
    async def uss_graph_traverse(
        start_node: str,
        strategy: str = "bfs",
        max_depth: int = 3,
        top_k: int = 10,
    ) -> dict:
        """[PENDING] BFS/MMR graph traversal on unified-search-rs Neo4j."""
        # USS-RS POST /v1/graph/traverse (`GraphTraverseRequest`, graph.rs:87-97) reads start_node_id, max_depth
        # plus limit; `strategy` has no route field.
        result = await dispatcher.dispatch(TOOL_NAME, {
            "start_node_id": start_node,
            "max_depth": max_depth,
            "limit": top_k,
        })
        return sanitizer.sanitize(result.body)
    return uss_graph_traverse
