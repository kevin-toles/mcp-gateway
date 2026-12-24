"""search_in facade handler — MCP-F-2 (GREEN).

Intent-level entry point for targeted knowledge shelf search.
Accepts a human-readable source name and maps it to the correct internal
collection. Exposes only three parameters to FastMCP schema generation:
query, source, max_results.

Reference: Shim layer abstraction pattern (CRE-3); trust boundary
enforcement (KB-6); enum-bounded routing signals (CRE-2).
"""

from __future__ import annotations

from src.security import tool_errors
from src.tool_dispatcher import ToolDispatcher
from src.tools._resolvers import SHELF_GRANULARITY, granularity_for, resolve_shelf_collection

TOOL_NAME = "search_in"


def _resolve_source(source: str) -> str:
    return resolve_shelf_collection(source)


def create_handler(dispatcher: ToolDispatcher, sanitizer=None):  # noqa: ANN001
    """Return an async handler with a 3-param signature for FastMCP schema generation.

    The returned handler exposes exactly: query, source, max_results.
    mmr_rerank and mmr_lambda are hardcoded and never appear in the schema.

    Args:
        dispatcher: ToolDispatcher for backend HTTP calls.
        sanitizer:  Accepted for compatibility with server.py factory calls;
                    not used — facade layer returns raw dispatcher result.
    """

    @tool_errors.coarse_errors(TOOL_NAME)
    async def search_in(
        query: str,
        source: str = "textbooks",
        max_results: int = 5,
        include_flagged_language: bool = False,  # AC-ETDI-1.0.619: flagged-language content only on request
    ) -> dict:
        """Search within a specific knowledge shelf.

        More targeted than `ask` — use when you know the type of content you need.

        Args:
            query: The question or concept to search for.
            source: Knowledge shelf to search. One of:
                - "textbooks" — book passages (default)
                - "code" — code implementation examples
                - "patterns" — design pattern / anti-pattern instances
                - "diagrams" — architecture ASCII diagrams
            max_results: Maximum number of results to return (default 5).
        """
        collection = _resolve_source(source)

        payload: dict = {
            "query": query,
            "collection": collection,
            "limit": max_results,
            "mmr_rerank": True,
            "include_graph": True,
        }
        granularity = granularity_for(collection, SHELF_GRANULARITY)
        if granularity:
            payload["granularity"] = granularity

        if include_flagged_language:  # AC-ETDI-1.0.619: forwarded unchanged when set
            payload["include_flagged_language"] = True
        result = await dispatcher.dispatch("knowledge_refine", payload)
        return tool_errors.checked(result.body, collection=payload.get("collection", ""), status_code=result.status_code, tool=TOOL_NAME)

    return search_in
