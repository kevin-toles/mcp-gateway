"""Tool-call safety for the Admin MCP Service (ETDI v0.275, user decision B1 (a), 2026-11-30).

mcp-gateway returns the full internal shape again; the external contract's shaping (src/security/external_contract.py)
is dormant, the seed of the Phase 2 Client-side service. What stays live, moved here unchanged from that module, is the
safety that is about errors and the audit, not shape:

- a backend error, a dispatcher exception or a bad argument reaches the caller as a coarse code — no crash text, no
  validation-library text (AC-ETDI-1.0.430/.431/.448) — and fails the MCP call, is_error (AC-.450);
- the error's own text goes to the audit log, and every call's outcome is audited with its request id, MCP session id
  plus JSON-RPC message id (AC-.426/.433/.446/.451).
"""

from __future__ import annotations

import contextvars
import json
import re
import uuid
from typing import Any

# §9 OQ#103 (DECIDED v0.257): the seven codes; its FOLLOW-UP (v0.421, due since OQ#94 v0.366) adds `timeout` for a
# backend 504 and the dispatcher's ToolTimeoutError — one vocabulary for the Admin path and the external contract.
# `partial` is a status, never an error (OQ#94: "show partial results"): it is no code here.
_COARSE_BY_STATUS: dict[int, str] = {401: "unauthorized", 403: "forbidden", 404: "not_found", 429: "rate_limited",
                                     502: "unavailable", 503: "unavailable", 504: "timeout"}


def coarse_error(status_code: int) -> str:
    """The external error code for a backend HTTP status."""
    if status_code in _COARSE_BY_STATUS:
        return _COARSE_BY_STATUS[status_code]
    return "invalid_request" if 400 <= status_code < 500 else "internal_error"


# One id per tool call (AC-ETDI-1.0.451, v0.265): set by the MCP middleware and the REST route for the call they serve,
# stamped on every audit entry the call writes, so its error_detail and outcome entries join.
_CALL_REQUEST_ID: contextvars.ContextVar[str] = contextvars.ContextVar("call_request_id", default="")


def begin_call(reuse: bool = False) -> contextvars.Token:
    """Give the tool call now starting its request id; reset with ``end_call``. ``reuse`` keeps the id already set by
    the HTTP request serving it (the REST route, so the middleware's entry joins too). An MCP call never reuses: over
    SSE every tool runs inside the long-lived stream request, whose id would then be shared by a whole session."""
    current = _CALL_REQUEST_ID.get()
    return _CALL_REQUEST_ID.set(current if reuse and current else uuid.uuid4().hex)


def end_call(token: contextvars.Token) -> None:
    _CALL_REQUEST_ID.reset(token)


def _request_context():
    """The current call's request id as an AuditContext; outside a call each entry gets its own id, never ""."""
    from src.security.audit import AuditContext

    return AuditContext(request_id=_CALL_REQUEST_ID.get() or uuid.uuid4().hex)


def _audit_log_path() -> str:
    from src.core.config import settings

    return settings.AUDIT_LOG_PATH


def _caller() -> tuple[str, str, str, str]:
    """(tenant, sub, tier, IP) of the MCP call being served (AC-ETDI-1.0.433): FastMCP's current HTTP request is the
    call's own POST /mcp/messages/, which OIDCAuthMiddleware authenticated into ``scope["state"]["auth"]``. Outside a
    request (a direct handler call) every part is empty."""
    try:
        from fastmcp.server.dependencies import get_http_request

        request = get_http_request()
    except Exception:
        return "", "", "", ""
    state = request.scope.get("state")
    auth = state.get("auth") if isinstance(state, dict) else getattr(state, "auth", None)
    client = request.scope.get("client")
    return (request.headers.get("x-tenant-id", ""), getattr(auth, "sub", "") or "", getattr(auth, "tier", "") or "",
            client[0] if client else "")


def _audit_error(tool: str, status_code: int, coarse: str, body: Any) -> None:
    """Write the backend's error text to the audit log (step 8: "its detail goes to the audit log")."""
    from pathlib import Path

    from src.security.audit import create_audit_entry

    tenant, sub, tier, ip = _caller()
    entry = create_audit_entry(tenant_id=tenant, actor_sub=sub, tier=tier, source_ip=ip, tool=tool or "unknown",
                               input_data={}, status="error", status_code=status_code, latency_ms=0.0,
                               error_code=coarse, context=_request_context())
    entry.error_detail = json.dumps(body, default=str)[:4000]
    path = Path(_audit_log_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(entry.to_json() + "\n")


def _validation_text(exc: Any) -> str:
    """A validation error in its usual shape — count, then each parameter plus its rule — without the input model's
    class name, the echoed input value or type, or the validation library's URL (AC-ETDI-1.0.448). Whether even the
    parameter is named is §9 OQ#108, still open."""
    errors = exc.errors(include_url=False, include_input=False, include_context=False)
    lines = [f"{len(errors)} validation error{'s' if len(errors) != 1 else ''}"]
    for e in errors:
        lines += [".".join(str(part) for part in e["loc"]) or "arguments", f"  {e['msg']}"]
    return "\n".join(lines)


def _mcp_message_ids(context: Any) -> tuple[str | None, str | None]:
    """(MCP session id, JSON-RPC message id) of the call being served (AC-ETDI-1.0.451, v0.266): the session id is the
    one the POST /mcp/messages/ carried (FastMCP's own session_id is a generated id on SSE, so it would not match the
    HTTP entry); the message id is FastMCP's request id, the JSON-RPC id."""
    session = rpc_id = None
    try:
        from fastmcp.server.dependencies import get_http_request

        session = get_http_request().query_params.get("session_id")
    except Exception:
        pass
    try:
        rpc_id = context.fastmcp_context.request_id
    except Exception:
        pass
    return session, rpc_id


def _result_body(result: Any) -> Any:
    """A FastMCP tool result as the body the tool returned: its structured content, else its text (parsed when JSON)."""
    if result is None:
        return None
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return structured
    text = "".join(getattr(part, "text", "") or "" for part in (getattr(result, "content", None) or []))
    try:
        return json.loads(text)
    except ValueError:
        return text or None


def _trace_requested() -> bool:
    """Whether the call's own POST /mcp/messages/ carries the Admin trace-this-call flag (AC-ETDI-1.0.481)."""
    from src.security.audit import trace_requested

    try:
        from fastmcp.server.dependencies import get_http_request

        return trace_requested(get_http_request().headers)
    except Exception:
        return False


def _audit_outcome(tool: str, arguments: dict, coarse: str | None, ids: tuple = (None, None),
                   result: Any = None) -> None:
    """The real outcome of one MCP tool call (AC-ETDI-1.0.451): ``mcp:tools/call:<tool>`` with status success, empty
    (AC-ETDI-1.0.481: a result that found nothing), or error plus its coarse code; arguments hashed like every audit
    entry. The HTTP POST that carried it is only "accepted".
    AC-ETDI-1.0.481 (v0.323): an errored, empty, Admin-traced or sampled call's entry is its full entry."""
    from pathlib import Path

    from src.security.audit import create_audit_entry, full_entry_reason, is_empty_result, make_full

    tenant, sub, tier, ip = _caller()
    arguments = arguments if isinstance(arguments, dict) else {}
    body = _result_body(result)
    outcome = "error" if coarse else "empty" if is_empty_result(body) else "success"
    entry = create_audit_entry(tenant_id=tenant, actor_sub=sub, tier=tier, source_ip=ip, tool=f"mcp:tools/call:{tool}",
                               input_data=arguments,
                               status=outcome,
                               status_code=_error_http_status(coarse) if coarse else 200, latency_ms=0.0,
                               error_code=coarse, context=_request_context(),
                               mcp_session_id=ids[0], jsonrpc_id=ids[1])
    reason = full_entry_reason(errored=outcome == "error", empty=outcome == "empty", traced=_trace_requested())
    if reason:
        make_full(entry, reason, arguments, body)
    path = Path(_audit_log_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(entry.to_json() + "\n")


def _pydantic_cause(exc: BaseException, kind: type) -> Any:
    """``exc`` or the first exception of type ``kind`` in its cause/context chain, else None."""
    seen: set[int] = set()
    node: BaseException | None = exc
    while node is not None and id(node) not in seen:
        if isinstance(node, kind):
            return node
        seen.add(id(node))
        node = node.__cause__ or node.__context__
    return None


def _audit_code(exc: Exception) -> str:
    """The audit entry's error_code for a failed MCP call: the coarse code of the backend's status when the call
    failed with the backend's own detail (AC-ETDI-1.0.714/.715 — BackendErrorResult, or a dispatcher failure carrying
    http_status), the coarse word itself when that is what failed the call, else internal_error. The audit vocabulary
    stays the coarse set whatever the agent sees."""
    from fastmcp.exceptions import ToolError

    from src.core.errors import BackendErrorResult

    if isinstance(exc, BackendErrorResult):
        return coarse_error(exc.status_code)
    if isinstance(getattr(exc, "http_status", None), int):
        return coarse_error(exc.http_status)
    return str(exc) if isinstance(exc, ToolError) and str(exc) in COARSE_HTTP_STATUS else "internal_error"


def validation_error_middleware():
    """FastMCP middleware: a tool call refused for its arguments — by FastMCP's own signature check (a missing or
    wrongly typed argument) or by the handler's input model — reaches the agent as ``_validation_text`` (AC-ETDI-1.0.448),
    never the library's text with the echoed input, the model's class name or the library URL."""
    from fastmcp.exceptions import ToolError
    from fastmcp.server.middleware import Middleware
    from pydantic import ValidationError

    from src.core.errors import UnsupportedCapabilityError

    class _CleanValidationErrors(Middleware):
        async def on_call_tool(self, context, call_next):
            name = getattr(context.message, "name", "") or "unknown"
            arguments = getattr(context.message, "arguments", None) or {}
            if name in RETIRED_TOOLS:   # AC-ETDI-1.0.501: never a bare "unknown tool"
                _audit_outcome(name, arguments, "not_found", _mcp_message_ids(context))
                raise ToolError(retired_text(name))
            token = begin_call()
            try:
                try:   # AC-ETDI-1.0.668: a retired control is refused by name before any backend call
                    refuse_retired_controls(name, arguments)
                except UnsupportedCapabilityError as refused:
                    _audit_outcome(name, arguments, UNSUPPORTED_CAPABILITY, _mcp_message_ids(context))
                    raise ToolError(str(refused)) from None
                return await self._call(context, call_next, name, arguments)
            finally:
                end_call(token)

        async def _call(self, context, call_next, name, arguments):
            ids = _mcp_message_ids(context)
            try:
                result = await call_next(context)
            except Exception as exc:
                refused = _pydantic_cause(exc, UnsupportedCapabilityError)
                if refused is not None:   # AC-ETDI-1.0.668: the input model refused a retired control, same words
                    _audit_outcome(name, arguments, UNSUPPORTED_CAPABILITY, ids)
                    raise ToolError(str(refused)) from None
                # pydantic's error itself (the handler's input model), or wrapped — fastmcp 3.4.0 as a ToolError,
                # fastmcp 3.4.7 as fastmcp.exceptions.ValidationError, the pydantic error as its cause
                invalid = _pydantic_cause(exc, ValidationError)
                if invalid is not None:
                    _audit_outcome(name, arguments, "invalid_request", ids)
                    raise ToolError(_validation_text(invalid)) from None
                coarse = _audit_code(exc)
                _audit_outcome(name, arguments, coarse, ids)
                raise
            failed = bool(getattr(result, "is_error", False))
            _audit_outcome(name, arguments, "internal_error" if failed else None, ids, result=result)
            return result

    return _CleanValidationErrors()


def coarse_errors(tool: str, *, external: bool = False):
    """Decorate a tool handler so a dispatcher exception fails the call (MCP is_error, AC-8.3).

    On the Admin service (the default) the call fails with the dispatcher's own message — the service plus status or
    the timeout, gateway text with no library text — so the agent sees the internal detail (AC-ETDI-1.0.715, v0.706:
    Admin returns the full internal shape, BEH-11.11 step 8 v0.275). Only the dormant external contract
    (``external=True``, Phase 2) coarsens it to ``rate_limited`` (an HTTP 429), ``timeout`` or ``unavailable`` (step
    8, v0.252). Either way the exception's message goes to the audit entry's ``error_detail``. Input validation errors
    are the caller's own input and still raise unchanged.
    """
    import functools

    from fastmcp.exceptions import ToolError

    from src.core.errors import BackendUnavailableError, CircuitOpenError, ToolTimeoutError
    from src.resilience.circuit_breaker import CircuitOpenError as BreakerOpenError

    def wrap(handler):
        @functools.wraps(handler)
        async def guarded(*args, **kwargs):
            try:
                out = await handler(*args, **kwargs)
            except (BackendUnavailableError, ToolTimeoutError, CircuitOpenError, BreakerOpenError) as exc:
                limited = isinstance(exc, BackendUnavailableError) and "HTTP 429" in (exc.detail or "")
                status = 429 if limited else 504 if isinstance(exc, ToolTimeoutError) else 503
                coarse = coarse_error(status)   # rate_limited, timeout (OQ#103 follow-up, v0.421) or unavailable
                _audit_error(tool, status, coarse, {"exception": type(exc).__name__, "message": str(exc)})
                failed = ToolError(coarse if external else str(exc))
                failed.http_status = status   # the REST tools route answers with it
                raise failed from None
            if isinstance(out, dict) and set(out) == {"error"} and out["error"] in COARSE_HTTP_STATUS:
                raise ToolError(out["error"])   # AC-ETDI-1.0.450: a projected backend error fails the call (is_error)
            return out
        return guarded
    return wrap


# The 13 USS-backed result tools, each served through its own handler on every front door: MCP and the REST tools
# route (AC-ETDI-1.0.443/.452). Named EXTERNAL_TOOLS before B1 (a); the dormant external contract re-exports that name.
HANDLER_TOOLS: frozenset[str] = frozenset(
    "ask search_in semantic_search hybrid_search knowledge_search knowledge_refine find_code_pattern pattern_search "
    "diagram_search uss_ring_search graph_traverse uss_graph_traverse uss_hydrate".split())

# Retired tools (AC-ETDI-1.0.501, OQ#124 closed, v0.370): unregistered — their USS-RS routes were retired in v0.22 —
# and a call to one, over MCP or the REST tools route, answers a clear "retired" error naming its replacement.
RETIRED_TOOLS: dict[str, str] = {
    "foundation_search": 'uss_ring_search(scope="theory")',
    "uss_scientific_search": 'uss_ring_search(scope="theory")',
    # ETDI-1.0.2988 (AC-ETDI-1.0.730, §9 OQ#125 option 4, R5): USS-RS no longer takes raw Cypher, for one release
    "graph_query": "graph_operation(operation, params) — operations: traverse, chapter_neighbours, concept_prerequisites, chapter_passages, chapter_lookup, concept_lookup, find_by_text, nodes_by_property, graph_counts, schema_summary",
    "uss_graph_query": "graph_operation(operation, params) — operations: traverse, chapter_neighbours, concept_prerequisites, chapter_passages, chapter_lookup, concept_lookup, find_by_text, nodes_by_property, graph_counts, schema_summary",
}


def retired_text(tool: str) -> str:
    """What an agent reads when it calls a retired tool."""
    return f"{tool} is retired: use {RETIRED_TOOLS[tool]} instead"

# ── Unsupported capability (§9 OQ#118 (c), AC-ETDI-1.0.668, user 2026-12-08) ─────────────────────────────────────
# The difficulty and Bloom-tier search controls are retired. Every entry point that took one refuses it the same way:
# one named, non-retryable 4xx error — never a silent ignore, a deprecation period or a fallback — before any backend
# is called. Kept apart from the coarse vocabulary (OQ#103) and from the result states: it is the caller's request
# for something that does not exist, not a failure, and retrying the same call can never succeed.
UNSUPPORTED_CAPABILITY = "unsupported_capability"
UNSUPPORTED_CAPABILITY_HTTP_STATUS = 400
RETIRED_SEARCH_CONTROLS: tuple[str, ...] = ("difficulty", "bloom_tier_filter", "bloom_tier_boost")
# The entry points that used to take a retired control — ask (difficulty), hybrid_search (bloom_tier_filter,
# bloom_tier_boost), knowledge_search plus knowledge_refine (bloom_tier_filter) — each refusing all three, so they
# reject the same way. Their input models refuse them too (src.models.schemas refuse_retired_search_controls).
RETIRED_CONTROLS_BY_TOOL: dict[str, tuple[str, ...]] = {
    tool: RETIRED_SEARCH_CONTROLS for tool in ("ask", "hybrid_search", "knowledge_search", "knowledge_refine")}


def unsupported_capability_text(parameter: str) -> str:
    """What the caller reads, the same words on every entry point."""
    return (f"{UNSUPPORTED_CAPABILITY}: {parameter} is not supported — difficulty and Bloom-tier search controls are "
            f"retired. Remove {parameter} from the call; this error is not retryable, the same call is refused every "
            f"time.")


def unsupported_capability(parameter: str):
    """The named error for ``parameter``."""
    from src.core.errors import UnsupportedCapabilityError

    return UnsupportedCapabilityError(parameter, unsupported_capability_text(parameter))


def refuse_retired_controls(tool: str, arguments: Any) -> None:
    """Raise the named error when a call carries a control its tool no longer takes (RETIRED_CONTROLS_BY_TOOL), any
    value (null included): presence is the request."""
    if not isinstance(arguments, dict):
        return
    for parameter in RETIRED_CONTROLS_BY_TOOL.get(tool, ()):
        if parameter in arguments:
            raise unsupported_capability(parameter)


def unsupported_capability_body(exc: Any) -> dict:
    """The REST body of the named error: its code, the parameter, not retryable, the MCP text."""
    return {"error": exc.code, "parameter": exc.parameter, "retryable": exc.retryable, "message": str(exc)}


# The HTTP status a coarse error answers with on the REST route.
COARSE_HTTP_STATUS: dict[str, int] = {"invalid_request": 400, "unauthorized": 401, "forbidden": 403, "not_found": 404,
                                      "rate_limited": 429, "unavailable": 503, "timeout": 504,
                                      "internal_error": 500}


def checked(body: Any, collection: str = "", status_code: int = 200, tool: str = "") -> Any:
    """A USS-RS response for the Admin service: the full internal body as it came, unless it is an error — an error
    status, or an error body with no results — which fails the call (is_error, AC-.450) as BackendErrorResult carrying
    the status plus USS-RS's own body, audit-logged too (AC-.430; AC-ETDI-1.0.715, v0.706: no coarse word on Admin). ``collection`` is accepted for the handlers' existing call
    shape and not used (it was the dormant contract's content-type hint)."""
    is_error_body = isinstance(body, dict) and "error" in body and not any(
        k in body for k in ("results", "ring_0", "rings", "nodes", "items"))
    if status_code >= 400 or is_error_body:
        from src.core.errors import BackendErrorResult

        status = status_code if status_code >= 400 else 500
        _audit_error(tool, status_code, coarse_error(status), body)
        # AC-ETDI-1.0.715 (v0.706): the Admin call fails (is_error) with USS-RS's own body, not a coarse word
        raise BackendErrorResult(status, body)
    if tool in SEARCH_TOOLS:
        return _search_status(body, tool, status_code)
    return body


# The 10 search tools whose responses carry the two status words (OQ#94, AC-ETDI-1.0.495, v0.366). graph_traverse,
# uss_graph_traverse and uss_hydrate are not searches; foundation_search and uss_scientific_search are retired
# (AC-ETDI-1.0.501, v0.370).
SEARCH_TOOLS: frozenset[str] = frozenset(
    "ask search_in semantic_search hybrid_search knowledge_search knowledge_refine find_code_pattern pattern_search "
    "diagram_search uss_ring_search".split())
STATUS_FIELDS: tuple[str, str] = ("execution_status", "retrieval_outcome")
STATUS_CONTRACT_MARKER = "status_contract"


def _search_status(body: Any, tool: str, status_code: int) -> Any:
    """Hold a search response to the two-word contract. Valid words pass unchanged; a word outside the set, or one
    field without the other, is a backend contract violation (``internal_error``, the raw value audited only); the
    gateway never derives either word.

    TRANSITIONAL (OQ#94 follow-up pending): a response with BOTH fields missing — USS-RS before its own change ships —
    passes through with the internal marker ``status_contract: "missing_from_backend"`` plus an audit entry. A
    follow-up pair switches this to strict (internal_error) once USS-RS sends the fields."""
    from pydantic import ValidationError

    from src.models.schemas import SearchStatus

    if not isinstance(body, dict):
        return body
    present = {k: body[k] for k in STATUS_FIELDS if k in body}
    if not present:
        _audit_contract_gap(tool, status_code)
        return {**body, STATUS_CONTRACT_MARKER: "missing_from_backend"}
    try:
        SearchStatus(**present)
    except ValidationError:
        _audit_error(tool, status_code, "internal_error", {"status_contract_violation": present})
        return {"error": "internal_error"}
    return body


def _audit_contract_gap(tool: str, status_code: int) -> None:
    """TRANSITIONAL: record that the backend sent neither status word (OQ#94)."""
    from pathlib import Path

    from src.security.audit import create_audit_entry

    tenant, sub, tier, ip = _caller()
    entry = create_audit_entry(tenant_id=tenant, actor_sub=sub, tier=tier, source_ip=ip, tool=tool or "unknown",
                               input_data={}, status="contract_gap", status_code=status_code, latency_ms=0.0,
                               error_code="status_contract_missing", context=_request_context())
    entry.error_detail = "execution_status and retrieval_outcome both missing from the backend response (transitional)"
    path = Path(_audit_log_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(entry.to_json() + "\n")


def _error_http_status(code: str) -> int:
    """The HTTP status an error code answers with: the coarse vocabulary plus the named unsupported_capability."""
    if code == UNSUPPORTED_CAPABILITY:
        return UNSUPPORTED_CAPABILITY_HTTP_STATUS
    return COARSE_HTTP_STATUS.get(code, 500)
