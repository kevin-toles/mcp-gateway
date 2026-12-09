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

# ── Difficulty filter with no tier to filter on (OQ#118 open) ────────────────────────────────────────────────────
# bloom_tier_level has no source today (null on every chapter), so the exact payload filter matches nothing and an
# ask with a difficulty answered an unexplained empty list. When the filtered search is empty, ask searches once more
# without the filter: if no candidate carries a tier at all, the unfiltered results go back with an internal-part
# marker saying the filter was not applied; if any candidate has a tier, the filter really excluded them and the empty
# answer stands (marked applied). Where the tier comes from, or retiring it, is OQ#118 — not decided here.

_MARKER = "difficulty_filter"


def _is_empty(body: object) -> bool:
    return isinstance(body, dict) and "error" not in body and not body.get("results")


def _tier(hit: object) -> object:
    if not isinstance(hit, dict):
        return None
    payload = hit.get("payload") if isinstance(hit.get("payload"), dict) else {}
    return payload.get("bloom_tier_level", hit.get("bloom_tier_level"))


async def _without_absent_tier(dispatcher: ToolDispatcher, payload: dict, filtered: dict, difficulty: str) -> dict:
    unfiltered_payload = {k: v for k, v in payload.items() if k != "bloom_tier_filter"}
    second = await dispatcher.dispatch("hybrid_search", unfiltered_payload)
    body = tool_errors.checked(second.body, collection=payload.get("collection", ""), status_code=second.status_code,
                               tool=TOOL_NAME)
    if isinstance(body, dict) and set(body) == {"error"}:
        return body   # a failed second call fails the tool call (coarse_errors), never a 200-empty
    candidates = body.get("results") if isinstance(body, dict) else None
    if candidates and all(_tier(hit) is None for hit in candidates):
        return {**body, _MARKER: {"requested": difficulty, "applied": False, "reason": "tier_absent"}}
    return {**filtered, _MARKER: {"requested": difficulty, "applied": True}}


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

        result = await dispatcher.dispatch("hybrid_search", payload)
        return tool_errors.checked(result.body, collection=payload.get("collection", ""), status_code=result.status_code, tool=TOOL_NAME)

    return ask
