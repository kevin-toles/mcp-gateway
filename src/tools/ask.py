"""ask facade handler — MCP-F-1 (GREEN).

Intent-level entry point for general software-engineering questions.
Encapsulates all hybrid_search routing parameters; exposes only two
parameters to FastMCP schema generation: query, max_results. There is no difficulty control: difficulty is retired
(ETDI §9 OQ#118 (c), AC-ETDI-1.0.668) and a call carrying it is refused with the named unsupported_capability error
(src.security.tool_errors.refuse_retired_controls) before this handler runs.

Reference: Shim layer decoupling pattern (CRE-3); enum-bounded routing
signals (CRE-2); MCP JSON-RPC tool handler pattern (KB-1).
"""

from __future__ import annotations

from src.models.schemas import HybridSearchInput
from src.security import tool_errors
from src.tool_dispatcher import ToolDispatcher

TOOL_NAME = "ask"


def create_handler(dispatcher: ToolDispatcher, sanitizer=None):  # noqa: ANN001
    """Return an async handler with a 2-param signature for FastMCP schema generation.

    The returned handler exposes exactly: query, max_results.
    All other hybrid_search parameters are hardcoded and never appear in
    the FastMCP tools/list schema.

    Args:
        dispatcher: ToolDispatcher for backend HTTP calls.
        sanitizer:  Accepted for compatibility with server.py factory calls;
                    not used — facade layer returns raw dispatcher result.
    """

    @tool_errors.coarse_errors(TOOL_NAME)
    async def ask(
        query: str,
        max_results: int = 10,
        include_flagged_language: bool = False,  # AC-ETDI-1.0.619: flagged-language content only on request
    ) -> dict:
        """Answer a general software-engineering question from the knowledge base.

        Uses hybrid search (semantic + keyword fusion). There is no difficulty control: results are not filtered or
        ranked by difficulty or level.

        Args:
            query: The software-engineering question or concept to search for.
            max_results: Maximum number of results to return (default 10).
        """
        validated = HybridSearchInput(
            query=query,
            top_k=max_results,
            mmr_rerank=False,
            include_graph=True,
        )

        payload: dict = {
            "query": validated.query,
            "collection": validated.collection,
            "limit": validated.top_k,
            "mmr_rerank": validated.mmr_rerank,
            "include_graph": validated.include_graph,
        }

        if include_flagged_language:  # AC-ETDI-1.0.619: forwarded unchanged when set
            payload["include_flagged_language"] = True
        result = await dispatcher.dispatch("hybrid_search", payload)
        return tool_errors.checked(result.body, collection=payload.get("collection", ""), status_code=result.status_code, tool=TOOL_NAME)

    return ask
