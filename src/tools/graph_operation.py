"""graph_operation tool handler — one USS-RS named graph operation (ETDI-1.0.2988, AC-ETDI-1.0.730, §9 OQ#125 option 4).

Posts ``{"operation", "params"}`` to USS-RS ``POST /v1/graph/operations``; the answer is
``{"operation", "count", "records"}`` (schema_summary adds ``queryable``). Agents never send Cypher: USS-RS runs each
operation's fixed query and refuses unknown params. Replaces graph_query and uss_graph_query (retired, RETIRED_TOOLS).
"""

from src.models.schemas import GraphOperationInput
from src.security import tool_errors
from src.security.output_sanitizer import OutputSanitizer
from src.security.signature_filter import without_signatures
from src.tool_dispatcher import ToolDispatcher

TOOL_NAME = "graph_operation"


def create_handler(dispatcher: ToolDispatcher, sanitizer: OutputSanitizer):
    """Return an async handler with a typed signature for FastMCP schema generation."""

    @tool_errors.coarse_errors(TOOL_NAME)
    async def graph_operation(operation: str, params: dict | None = None) -> dict:
        """Run one named query on the knowledge graph.

        Args:
            operation: One of traverse, chapter_neighbours, concept_prerequisites, chapter_passages, chapter_lookup, concept_lookup, find_by_text, nodes_by_property, graph_counts, schema_summary.
            params: The operation's parameters (see the tool description); unknown keys are refused.
        """
        validated = GraphOperationInput(operation=operation, params=params if params is not None else {})
        payload = {"operation": validated.operation, "params": validated.params}
        result = await dispatcher.dispatch(TOOL_NAME, payload)
        body = sanitizer.sanitize(without_signatures(result.body))   # AC-ETDI-1.0.584
        return tool_errors.checked(body, collection="", status_code=result.status_code, tool=TOOL_NAME)

    return graph_operation
