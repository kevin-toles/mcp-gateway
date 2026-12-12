"""The semantic_search protocol-integrity call shared by the live integration test and its in-process backend-down
twin (ETDI-1.0.3127/.3128, AC-ETDI-1.0.762): either the backend answers, or the tool answers an error naming the backend
— both are valid MCP responses. Window 3 of the OQ#125 landing (2026-12-12) found the live test failing whenever the
backend was down, because `call_tool` raises on an error result by default."""

ARGS = {"query": "integration test", "source": "all", "top_k": 3, "threshold": 0.5}


async def call_semantic_search(client):
    """Call semantic_search the way the integration test does; return the CallToolResult — a backend error comes back as
    the tool's error result (is_error, text naming the backend), not a raised ToolError (ETDI-1.0.3128)."""
    return await client.call_tool("semantic_search", ARGS, raise_on_error=False)
