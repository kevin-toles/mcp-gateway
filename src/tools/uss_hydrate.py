"""uss_hydrate — unified-search-rs :8089 POST /v1/hydrate [PENDING]."""
from src.security.output_sanitizer import OutputSanitizer
from src.security import tool_errors
from src.tool_dispatcher import ToolDispatcher

TOOL_NAME = "uss_hydrate"

def create_handler(dispatcher: ToolDispatcher, sanitizer: OutputSanitizer):
    @tool_errors.coarse_errors(TOOL_NAME)
    async def uss_hydrate(ids: list[str], collection: str = "", retrieval_session_id: str = "") -> dict:
        """[PENDING] Retrieve full chunk content by vector IDs on unified-search-rs."""
        # AC-ETDI-1.0.445: USS-RS's HydrateRequest is {retrieval_session_id, hydrate} (uss-core token_advisor.rs); a
        # collection rides in each id as `{collection}_{point id}` (hydrate.rs plan_lookups). USS-RS reads but does not
        # use retrieval_session_id today, so it defaults to "" unless the caller has one from a manifest.
        prefix = f"{collection}_" if collection else ""
        hydrate = [i if not prefix or i.startswith(prefix) else f"{prefix}{i}" for i in ids]
        payload: dict = {"retrieval_session_id": retrieval_session_id, "hydrate": hydrate}
        result = await dispatcher.dispatch(TOOL_NAME, payload)
        return tool_errors.checked(sanitizer.sanitize(result.body), status_code=result.status_code, tool=TOOL_NAME)
    return uss_hydrate
