"""uss_embed — unified-search-rs POST /v1/embed; the dispatcher route sends ``text`` as ``?q=`` (the route reads only the query)."""
from src.security.output_sanitizer import OutputSanitizer
from src.tool_dispatcher import ToolDispatcher

TOOL_NAME = "uss_embed"

def create_handler(dispatcher: ToolDispatcher, sanitizer: OutputSanitizer):
    async def uss_embed(text: str) -> dict:
        """[PENDING] Embed text into 384-dim MiniLM vector on unified-search-rs."""
        result = await dispatcher.dispatch(TOOL_NAME, {"text": text})
        return sanitizer.sanitize(result.body)
    return uss_embed
