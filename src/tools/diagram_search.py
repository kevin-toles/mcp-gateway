"""diagram_search tool handler — semantic search over KB ASCII / sequence diagrams.

Searches the ``ascii_diagrams`` Qdrant collection (diagrams extracted from platform
textbooks) through USS-RS ``/v1/search/hybrid`` with ``collection="ascii_diagrams"``.
USS-RS encodes the query with the COS embedding profile, the same space V016 embeds
each diagram's caption plus content in (ETDI BEH-08.03 step 2; §9 OQ#82 (B)).

When ``diagram_type`` is provided the tool fetches 3× the requested limit from USS
and post-filters on the ``diagram_type`` payload field before truncating to ``limit``.

Diagram type distribution in the collection (from 10,035 points):
  - ascii     — plain ASCII art boxes / trees  (~75%)
  - sequence  — UML-style sequence / interaction diagrams (~25%)
  - box_flow  — box-and-arrow flow diagrams (<1%)
"""

from src.models.schemas import DiagramSearchInput
from src.security.output_sanitizer import OutputSanitizer
from src.security import tool_errors
from src.tool_dispatcher import ToolDispatcher

TOOL_NAME = "diagram_search"

# Over-fetch multiplier when diagram_type filter is active.
# Fetching 3× improves recall for post-filtering without significant latency cost.
_FILTER_OVERFETCH = 3


def create_handler(dispatcher: ToolDispatcher, sanitizer: OutputSanitizer):
    """Return an async handler with a typed signature for FastMCP schema generation."""

    @tool_errors.coarse_errors(TOOL_NAME)
    async def diagram_search(
        query: str,
        diagram_type: str | None = None,
        limit: int = 10,
        top_k: int | None = None,
        include_flagged_language: bool = False,  # AC-ETDI-1.0.619: flagged-language content only on request
    ) -> dict:
        """Search KB architecture diagrams using natural-language descriptions.

        Retrieves diagrams extracted from platform textbooks (chapters, code
        walkthroughs, architecture guides) by semantic similarity of the query
        to each diagram's caption plus text, so descriptions like "microservices
        call flow" or "hexagonal architecture layers" can match a diagram even
        when the exact words don't appear in it.

        Args:
            query: Natural-language description of the diagram you're looking for.
                E.g., 'layered architecture', 'event-driven message flow',
                'dependency injection container', 'circuit breaker state machine'.
            diagram_type: Optional filter restricting results to one type:
                - 'ascii'    — plain ASCII art (boxes, trees, borders)
                - 'sequence' — UML sequence / interaction diagrams
                - 'box_flow' — box-and-arrow flow / decision diagrams
                Omit (or pass null) to search all diagram types.
            limit: Maximum results to return (1-30, default 10).
            top_k: Alias for ``limit`` (LLM-friendly name). When both are
                provided, ``top_k`` takes precedence.
        """
        # Accept top_k as an alias so LLMs that prefer that name are not rejected
        # at the MCP protocol layer before Pydantic validation even runs.
        if top_k is not None:
            limit = top_k
        validated = DiagramSearchInput(
            query=query,
            diagram_type=diagram_type,
            limit=limit,
        )

        # When filtering by diagram_type, over-fetch so post-filtering has
        # enough candidates to fill the requested limit.
        fetch_limit = validated.limit * _FILTER_OVERFETCH if validated.diagram_type else validated.limit

        payload: dict = {
            "query": validated.query,
            "collection": "ascii_diagrams",
            "limit": fetch_limit,
            "include_graph": False,  # diagram search ranks by vector only (Diagram nodes exist, V017)
        }

        if include_flagged_language:  # AC-ETDI-1.0.619: forwarded unchanged when set
            payload["include_flagged_language"] = True
        result = await dispatcher.dispatch(TOOL_NAME, payload)
        sanitized = sanitizer.sanitize(result.body)

        # Post-filter on diagram_type if requested, then truncate to validated.limit.
        if validated.diagram_type and isinstance(sanitized, dict):
            results_key = next(
                (k for k in ("results", "hits", "items") if k in sanitized),
                None,
            )
            if results_key and isinstance(sanitized.get(results_key), list):
                filtered = [
                    r
                    for r in sanitized[results_key]
                    if (isinstance(r, dict) and r.get("payload", {}).get("diagram_type") == validated.diagram_type)
                ]
                sanitized = {
                    **sanitized,
                    results_key: filtered[: validated.limit],
                    "total": len(filtered[: validated.limit]),
                    "diagram_type_filter": validated.diagram_type,
                }

        return tool_errors.checked(sanitized, collection="ascii_diagrams", status_code=result.status_code, tool=TOOL_NAME)

    return diagram_search
