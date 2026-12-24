"""semantic_search tool handler — WBS-MCP8.

Accepts a human-readable ``source`` parameter and resolves it to the
internal backend collection name via ``resolve_search_collection()``.
Callers never see or need to know internal collection routing values.

Factory creates a closure that validates input via Pydantic,
dispatches to the semantic-search backend, and sanitizes output.
"""

from src.models.schemas import SemanticSearchInput
from src.security.output_sanitizer import OutputSanitizer
from src.security import tool_errors
from src.tool_dispatcher import ToolDispatcher
from src.tools._resolvers import SEARCH_GRANULARITY, granularity_for, resolve_search_collection

TOOL_NAME = "semantic_search"


def create_handler(dispatcher: ToolDispatcher, sanitizer: OutputSanitizer):
    """Return an async handler with a typed signature for FastMCP schema generation."""

    @tool_errors.coarse_errors(TOOL_NAME)
    async def semantic_search(
        query: str,
        source: str = "all",
        top_k: int = 10,
        threshold: float = 0.5,
        include_flagged_language: bool = False,  # AC-ETDI-1.0.619: flagged-language content only on request
    ) -> dict:
        """Search across code, documentation, and textbooks using semantic similarity.

        Args:
            source: Knowledge collection to search. One of:
                - "all"       — search across all collections (default)
                - "code"      — code implementation examples
                - "docs"      — documentation
                - "textbooks" — textbook chapter prose
        """
        collection = resolve_search_collection(source)
        validated = SemanticSearchInput(
            query=query,
            collection=collection,
            top_k=top_k,
            threshold=threshold,
        )
        # Map MCP param names → semantic-search API param names
        payload = validated.model_dump()
        payload["limit"] = payload.pop("top_k")
        # USS-RS /v1/search/hybrid has no score threshold and refuses unknown fields, so `threshold` is not sent (the
        # pre-2026-10-26 binary ignored `min_score`; the current one 422s it)
        payload.pop("threshold", None)
        granularity = granularity_for(validated.collection, SEARCH_GRANULARITY)
        if granularity:
            payload["granularity"] = granularity
        if include_flagged_language:  # AC-ETDI-1.0.619: forwarded unchanged when set
            payload["include_flagged_language"] = True
        result = await dispatcher.dispatch(TOOL_NAME, payload)
        return tool_errors.checked(sanitizer.sanitize(result.body), collection=payload.get("collection", ""), status_code=result.status_code, tool=TOOL_NAME)

    return semantic_search
