"""uss_ring_search — unified-search-rs :8089 GET /v1/search/rings [PENDING]."""
from src.security.output_sanitizer import OutputSanitizer
from src.security import external_contract
from src.tool_dispatcher import ToolDispatcher

TOOL_NAME = "uss_ring_search"

def create_handler(dispatcher: ToolDispatcher, sanitizer: OutputSanitizer):
    async def uss_ring_search(
        q: str,
        collection: str = "",
        mmr_strategy: str = "",
        scope: str = "",
        include_code_chunks: bool = False,
        include_diagrams: bool = False,
    ) -> dict:
        """Concentric ring search on unified-search-rs: Ring 0 hit, Rings 1, 2, 3 and 5 (Ring 4 retired).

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
        result = await dispatcher.dispatch(TOOL_NAME, external_contract.outbound(payload), method="GET")
        return external_contract.project(sanitizer.sanitize(result.body), collection=payload.get("collection", ""))
    return uss_ring_search
