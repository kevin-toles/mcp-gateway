"""pattern_search tool handler — code pattern and anti-pattern retrieval.

Specialized search within code pattern collections. Routes to:
  - 'good'  → code_good_patterns (canonical positive examples)
  - 'bad'   → code_bad_patterns (372K raw bad-code instances with rule_id,
               repo, file, line_start/end, code, fix_commit; subset also has
               function and code_type fields)
  - 'all'   → fan-out across all primary collections (includes both
               pattern collections + chapters, code_chunks, etc.)

Use this tool when you are looking for code patterns, design patterns,
anti-patterns, or "right way / wrong way" code examples.
"""

from src.models.schemas import PatternSearchInput
from src.security.output_sanitizer import OutputSanitizer
from src.security import tool_errors
from src.tool_dispatcher import ToolDispatcher

TOOL_NAME = "pattern_search"

# Maps pattern_type → USS collection value
# 'bad' routes to code_bad_patterns (raw bad-code instances);
# 'good' routes to code_good_patterns (canonical positive examples);
# pattern_instances (before/after pairs) is included in 'all' fan-out.
_PATTERN_COLLECTION_MAP: dict[str, str] = {
    "good": "code_good_patterns",
    "bad": "code_bad_patterns",
    "all": "all",
}


def create_handler(dispatcher: ToolDispatcher, sanitizer: OutputSanitizer):
    """Return an async handler with a typed signature for FastMCP schema generation."""

    @tool_errors.coarse_errors(TOOL_NAME)
    async def pattern_search(
        query: str,
        pattern_type: str = "all",
        limit: int = 10,
        include_flagged_language: bool = False,  # AC-ETDI-1.0.619: flagged-language content only on request
    ) -> dict:
        """Search code pattern and anti-pattern collections.

        Returns code examples demonstrating correct patterns, anti-patterns,
        or both. When pattern_type='all', results are drawn from all primary
        collections (not just pattern collections) which can surface textbook
        discussions of the pattern alongside code examples.

        Args:
            query: Pattern description or code smell to search for.
                E.g., 'singleton pattern', 'god class', 'dependency injection'.
            pattern_type: Which pattern collection(s) to search:
                - 'good' — canonical positive code examples
                - 'bad'  — raw bad-code instances
                - 'all'  — every pattern source (broadest coverage)
            limit: Maximum results (1-30, default 10).
        """
        validated = PatternSearchInput(
            query=query,
            pattern_type=pattern_type,
            limit=limit,
        )
        collection = _PATTERN_COLLECTION_MAP[validated.pattern_type]
        payload: dict = {
            "query": validated.query,
            "collection": collection,
            "limit": validated.limit,
            "include_graph": True,
        }
        if include_flagged_language:  # AC-ETDI-1.0.619: forwarded unchanged when set
            payload["include_flagged_language"] = True
        result = await dispatcher.dispatch(TOOL_NAME, payload)
        return tool_errors.checked(sanitizer.sanitize(result.body), collection=payload.get("collection", ""), status_code=result.status_code, tool=TOOL_NAME)

    return pattern_search
