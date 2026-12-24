"""knowledge_search tool handler — Issue #6: consolidated KB search.

Batteries-included search across the full knowledge base (all 6 primary
collections: chapters, code_chunks, textbook_code, pattern_instances,
code_good_patterns, repo_concepts). Taxonomy query expansion is retired (OQ#81).

Use this tool when you want broad knowledge retrieval from the textbook
library. Prefer `knowledge_refine` when you know the target collection.
"""

from src.models.schemas import KnowledgeSearchInput
from src.security.output_sanitizer import OutputSanitizer
from src.security import tool_errors
from src.tool_dispatcher import ToolDispatcher

TOOL_NAME = "knowledge_search"


def create_handler(dispatcher: ToolDispatcher, sanitizer: OutputSanitizer):
    """Return an async handler with a typed signature for FastMCP schema generation."""

    @tool_errors.coarse_errors(TOOL_NAME)
    async def knowledge_search(
        query: str,
        limit: int = 10,
        expand_taxonomy: bool = False,
        mmr_rerank: bool = False,
        mmr_lambda: float = 0.5,
        include_flagged_language: bool = False,  # AC-ETDI-1.0.619: flagged-language content only on request
    ) -> dict:
        """Search all KB collections (textbooks, code, patterns).

        Fans out across book chapters, code examples, design patterns and repository
        concepts in a single call.

        Args:
            query: Natural language question or concept to retrieve knowledge for.
            limit: Maximum results to return (1-50, default 10).
            expand_taxonomy: Retired (taxonomy query expansion is no longer available); True is refused.
            mmr_rerank: Apply Maximal Marginal Relevance reranking for diversity.
                Useful when results from multiple collections are too similar.
            mmr_lambda: MMR tuning — 0.0=maximum diversity, 1.0=maximum relevance.
                Only used when mmr_rerank=True.
        """
        validated = KnowledgeSearchInput(
            query=query,
            limit=limit,
            expand_taxonomy=expand_taxonomy,
            mmr_rerank=mmr_rerank,
            mmr_lambda=mmr_lambda,
        )
        payload: dict = {
            "query": validated.query,
            "collection": "all",
            "limit": validated.limit,
            "include_graph": True,
            "mmr_rerank": validated.mmr_rerank,
            "mmr_lambda": validated.mmr_lambda,
        }
        if include_flagged_language:  # AC-ETDI-1.0.619: forwarded unchanged when set
            payload["include_flagged_language"] = True
        result = await dispatcher.dispatch(TOOL_NAME, payload)
        return tool_errors.checked(sanitizer.sanitize(result.body), collection=payload.get("collection", ""), status_code=result.status_code, tool=TOOL_NAME)

    return knowledge_search
