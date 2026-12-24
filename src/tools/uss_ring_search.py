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
        scope: str = "",
        include_code_chunks: bool = False,
        include_diagrams: bool = False,
        include_flagged_language: bool = False,  # AC-ETDI-1.0.619: flagged-language content only on request
    ) -> dict:
        """Concentric search on unified-search-rs: the best match (ring_0) plus related material grouped in rings by level.

        Args:
            q: What to search for.
            scope: se (default) | theory | all.
            include_code_chunks: Also return the code blocks of the hit's own chapter.
            include_diagrams: Also return the diagrams that illustrate the hit's concept.
        """
        # AC-ETDI-1.0.543 (v0.479): no collection — the rings route never read it; scope selects the corpus
        payload: dict = {"q": q}
        if scope:
            payload["scope"] = scope
        # GET /v1/search/rings query booleans (USS-RS RingSearchParams); omitted = false
        if include_code_chunks:
            payload["include_code_chunks"] = "true"
        if include_diagrams:
            payload["include_diagrams"] = "true"
        if include_flagged_language:  # AC-ETDI-1.0.619: forwarded unchanged when set
            payload["include_flagged_language"] = "true"
        result = await dispatcher.dispatch(TOOL_NAME, payload, method="GET")
        return tool_errors.checked(sanitizer.sanitize(result.body), status_code=result.status_code, tool=TOOL_NAME)
    return uss_ring_search
