"""uss_ring_search — unified-search-rs GET /v1/search/rings, returned whole by the Admin MCP Service: ring_0, the rings by
level with each item's score, ring_level plus edge_type (ETDI v0.275 B1 (a), AC-ETDI-1.0.463)."""
from src.security.output_sanitizer import OutputSanitizer
from src.security import tool_errors
from src.tool_dispatcher import ToolDispatcher

TOOL_NAME = "uss_ring_search"

def create_handler(dispatcher: ToolDispatcher, sanitizer: OutputSanitizer):
    @tool_errors.coarse_errors(TOOL_NAME)
    async def uss_ring_search(
        q: str,
        collection: str = "",
        mmr_strategy: str = "",
        scope: str = "",
        include_code_chunks: bool = False,
        include_diagrams: bool = False,
    ) -> dict:
        """Concentric search on unified-search-rs: the best match (ring_0) plus related material grouped in rings by level.

        Args:
            q: What to search for.
            collection: Collection to search ("" = the service default).
            mmr_strategy: MMR mode ("" = the service default).
            scope: se (default) | theory | all.
            include_code_chunks: Also return the code blocks of the hit's own chapter.
            include_diagrams: Also return the diagrams that illustrate the hit's concept.
        """
        payload: dict = {"q": q}
        if collection:
            payload["collection"] = collection
        if mmr_strategy:
            payload["mmr_strategy"] = mmr_strategy
        if scope:
            payload["scope"] = scope
        # GET /v1/search/rings query booleans (USS-RS RingSearchParams); omitted = false
        if include_code_chunks:
            payload["include_code_chunks"] = "true"
        if include_diagrams:
            payload["include_diagrams"] = "true"
        result = await dispatcher.dispatch(TOOL_NAME, payload, method="GET")
        return tool_errors.checked(sanitizer.sanitize(result.body), collection=payload.get("collection", ""), status_code=result.status_code, tool=TOOL_NAME)
    return uss_ring_search
