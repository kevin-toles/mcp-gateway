"""uss_graph_traverse — unified-search-rs POST /v1/graph/traverse: one row per distinct node reached from one start
node: {id, label, depth} — the external row (ETDI BEH-11.11 step 8, §9 OQ#83 re-decided v0.248)."""
from src.security.output_sanitizer import OutputSanitizer
from src.security import external_contract
from src.tool_dispatcher import ToolDispatcher

TOOL_NAME = "uss_graph_traverse"

def create_handler(dispatcher: ToolDispatcher, sanitizer: OutputSanitizer):
    @external_contract.coarse_errors(TOOL_NAME)
    async def uss_graph_traverse(
        start_node: str,
        max_depth: int = 3,
        top_k: int = 10,
    ) -> dict:
        """Breadth-first graph traversal from one start node on unified-search-rs Neo4j (/v1/graph/traverse)."""
        # USS-RS POST /v1/graph/traverse (`GraphTraverseRequest`, graph.rs:87-97) reads start_node_id, max_depth
        # plus limit.
        result = await dispatcher.dispatch(TOOL_NAME, external_contract.outbound({
            "start_node_id": start_node,
            "max_depth": max_depth,
            "limit": top_k,
        }))
        return external_contract.project(sanitizer.sanitize(result.body), status_code=result.status_code, tool=TOOL_NAME)
    return uss_graph_traverse
