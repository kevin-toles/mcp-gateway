"""uss_scientific_search — unified-search-rs :8089 POST /v1/search/scientific [PENDING]."""
from src.models.schemas import USSScientificSearchInput
from src.security.output_sanitizer import OutputSanitizer
from src.security import external_contract
from src.tool_dispatcher import ToolDispatcher

TOOL_NAME = "uss_scientific_search"

def create_handler(dispatcher: ToolDispatcher, sanitizer: OutputSanitizer):
    @external_contract.coarse_errors(TOOL_NAME)
    async def uss_scientific_search(query: str, top_k: int | None = None, limit: int | None = None) -> dict:
        """[PENDING] Scientific/theoretical grounding search on unified-search-rs.

        Args:
            query: What to search for.
            top_k: Maximum results (1-50, default 10).
            limit: Alias for ``top_k``; when both are given they must agree.
        """
        validated = USSScientificSearchInput(query=query, top_k=top_k, limit=limit)
        result = await dispatcher.dispatch(TOOL_NAME, external_contract.outbound({"query": validated.query, "top_k": validated.top_k}))
        return external_contract.project(sanitizer.sanitize(result.body), status_code=result.status_code, tool=TOOL_NAME)
    return uss_scientific_search
