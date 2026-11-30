"""External result contract — ETDI-1.0 BEH-11.11 step 8 (v0.248, AC-ETDI-1.0.419/.420).

"mcp-gateway builds it from an explicit allowlist … a flat ordered list; each item a neutral id (step 3) plus a content
type (`chapter`, `passage`, `code_example`, `diagram` …) plus the step 3 kept content; … nothing else visible — no
score, rank, ring number or ring grouping, `edge_type` or `path_types`, hybrid score fields, `training_signal`,
`bridged_by` or `bridge_concepts`, `suggested_searches` reason or relevance, nor the score inside `secondary_tags`; the
`include_internal` query parameter retires from the external path; a traverse row is `id`, `label` plus `depth` only".

Step 3 kept content: "passage text, level (`granularity` plus `bloom_tier_level`), subdomain, KF plus the chapter
heading". Every item is rebuilt from the named fields below, so a field USS-RS adds later stays hidden unless it is
added here. USS-RS's own responses stay complete: they are the internal contract (step 7).

Ids are passed through as USS-RS sends them: they are neutral only when USS-RS runs with
``USS_NEUTRAL_ATTRIBUTION=true`` (step 3).

Not built here, OPEN in the design: the coarse result state (§9 OQ#94: field name, shape, partial counting — USS-RS
sends no partial signal today, §9 OQ#33 (a)); the shape chosen by the JWT tier (§9 OQ#99, .1692/.1693); the passage
cap plus result cap values (step 10).
"""

from __future__ import annotations

import contextvars
import json
import re
import uuid
from typing import Any

# Request keys that never leave the gateway (step 8: `include_internal` retires from the external path).
_INTERNAL_REQUEST_KEYS: frozenset[str] = frozenset({"include_internal"})

# Content type by collection (USS-RS hydrate's consumer-safe labels, `routes/hydrate.rs` map_collection_to_source);
# text collections take the unit's own `granularity`.
_TEXT_COLLECTIONS: frozenset[str] = frozenset({"chapters", "passages", "foundation_chapters", "scientific_chapters"})
_TYPE_BY_COLLECTION: dict[str, str] = {
    "code_chunks": "code_example",
    "textbook_code": "code_example",
    "ascii_diagrams": "diagram",
    "pattern_instances": "design_pattern",
    "code_good_patterns": "design_pattern",
    "code_bad_patterns": "design_pattern",
    "repo_concepts": "concept",
}

# Kept content, named once: output key ← the USS-RS field(s) it is read from, first present wins.
_KEPT: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("label", ("label",)),                                    # step 3 neutral label (neutral mode only)
    ("content", ("content",)),                                # passage text, code, diagram text
    ("chapter_title", ("chapter_title",)),                    # the chapter heading
    ("granularity", ("granularity",)),                        # level
    ("bloom_tier_level", ("bloom_tier_level",)),              # level
    ("subdomain", ("subdomain", "primary_subdomain")),
    ("knowledge_function", ("knowledge_function", "primary_kf")),
    ("language", ("language",)),                              # code examples
    ("diagram_type", ("diagram_type",)),                      # diagrams
    ("caption", ("caption",)),                                # diagrams
)
# The parts of a secondary tag that say what a result is (step 8: not its score).
_SECONDARY_TAG_KEPT: tuple[str, ...] = ("domain", "subdomain", "kf")

# Every key an external response may carry (the leak tests assert nothing outside it).
ALLOWED_KEYS: frozenset[str] = frozenset(
    {"results", "suggested_searches", "suggested_searches_heading", "id", "type", "depth", "concept", "error",
     "secondary_tags"} | {k for k, _ in _KEPT} | set(_SECONDARY_TAG_KEPT)
)


def outbound(payload: dict) -> dict:
    """The request a tool forwards to USS-RS: never `include_internal` (step 8)."""
    return {k: v for k, v in payload.items() if k not in _INTERNAL_REQUEST_KEYS}


# Coarse external errors by HTTP status (step 8, v0.252: "an error reaches the agent as a coarse external error naming
# no implementation detail"). No vocabulary is decided; this is the conventional set, built pending a decision.
_COARSE_BY_STATUS: dict[int, str] = {401: "unauthorized", 403: "forbidden", 404: "not_found", 429: "rate_limited",
                                     502: "unavailable", 503: "unavailable", 504: "unavailable"}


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


def _audit_outcome(tool: str, arguments: dict, coarse: str | None, ids: tuple = (None, None)) -> None:
    """The real outcome of one MCP tool call (AC-ETDI-1.0.451): ``mcp:tools/call:<tool>`` with status success, or error
    plus its coarse code; arguments hashed like every audit entry. The HTTP POST that carried it is only "accepted"."""
    from pathlib import Path

    from src.security.audit import create_audit_entry

    tenant, sub, tier, ip = _caller()
    entry = create_audit_entry(tenant_id=tenant, actor_sub=sub, tier=tier, source_ip=ip, tool=f"mcp:tools/call:{tool}",
                               input_data=arguments if isinstance(arguments, dict) else {},
                               status="error" if coarse else "success",
                               status_code=COARSE_HTTP_STATUS.get(coarse, 500) if coarse else 200, latency_ms=0.0,
                               error_code=coarse, context=_request_context(),
                               mcp_session_id=ids[0], jsonrpc_id=ids[1])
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


def validation_error_middleware():
    """FastMCP middleware: a tool call refused for its arguments — by FastMCP's own signature check (a missing or
    wrongly typed argument) or by the handler's input model — reaches the agent as ``_validation_text`` (AC-ETDI-1.0.448),
    never the library's text with the echoed input, the model's class name or the library URL."""
    from fastmcp.exceptions import ToolError
    from fastmcp.server.middleware import Middleware
    from pydantic import ValidationError

    class _CleanValidationErrors(Middleware):
        async def on_call_tool(self, context, call_next):
            name = getattr(context.message, "name", "") or "unknown"
            arguments = getattr(context.message, "arguments", None) or {}
            token = begin_call()
            try:
                return await self._call(context, call_next, name, arguments)
            finally:
                end_call(token)

        async def _call(self, context, call_next, name, arguments):
            ids = _mcp_message_ids(context)
            try:
                result = await call_next(context)
            except Exception as exc:
                # pydantic's error itself (the handler's input model), or wrapped — fastmcp 3.4.0 as a ToolError,
                # fastmcp 3.4.7 as fastmcp.exceptions.ValidationError, the pydantic error as its cause
                invalid = _pydantic_cause(exc, ValidationError)
                if invalid is not None:
                    _audit_outcome(name, arguments, "invalid_request", ids)
                    raise ToolError(_validation_text(invalid)) from None
                coarse = str(exc) if isinstance(exc, ToolError) and str(exc) in COARSE_HTTP_STATUS else "internal_error"
                _audit_outcome(name, arguments, coarse, ids)
                raise
            failed = bool(getattr(result, "is_error", False))
            _audit_outcome(name, arguments, "internal_error" if failed else None, ids)
            return result

    return _CleanValidationErrors()


def coarse_errors(tool: str):
    """Decorate a tool handler so a dispatcher exception fails the call with only its coarse code (step 8, v0.252).

    BackendUnavailableError, ToolTimeoutError and CircuitOpenError name the backend service, its status or the
    timeout; the call still fails (MCP is_error, AC-8.3) but carries only ``rate_limited`` (an HTTP 429) or
    ``unavailable``, and the exception's message goes to the audit entry's ``error_detail``. Input validation errors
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
                coarse = "rate_limited" if limited else "unavailable"
                status = 429 if limited else 504 if isinstance(exc, ToolTimeoutError) else 503
                _audit_error(tool, status, coarse, {"exception": type(exc).__name__, "message": str(exc)})
                raise ToolError(coarse) from None
            if isinstance(out, dict) and set(out) == {"error"} and out["error"] in COARSE_HTTP_STATUS:
                raise ToolError(out["error"])   # AC-ETDI-1.0.450: a projected backend error fails the call (is_error)
            return out
        return guarded
    return wrap


# The 15 USS-backed result tools the external contract covers (step 8; mcp-gateway c2e7c7a), on every front door:
# MCP and the REST tools route (AC-ETDI-1.0.443).
EXTERNAL_TOOLS: frozenset[str] = frozenset(
    "ask search_in semantic_search hybrid_search knowledge_search knowledge_refine find_code_pattern pattern_search "
    "diagram_search foundation_search uss_scientific_search uss_ring_search graph_traverse uss_graph_traverse "
    "uss_hydrate".split())

# The HTTP status a coarse error answers with on the REST route.
COARSE_HTTP_STATUS: dict[str, int] = {"invalid_request": 400, "unauthorized": 401, "forbidden": 403, "not_found": 404,
                                      "rate_limited": 429, "unavailable": 503, "internal_error": 500}


_RAW_POINT_ID = re.compile(
    r"^(?:[a-z0-9_]+_)?(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9]+)$", re.I)


def refuse_raw_point_ids(ids: list[str], tool: str) -> None:
    """Fail the call ``not_found`` when any id is a raw Qdrant point id (AC-ETDI-1.0.436, BEH-11.11 step 8, v0.257).

    Point ids are uuid5 of the tier key (BEH-08.02 step 2), so they are computable; until the opaque-id table of §9
    OQ#96 (b) exists the external path accepts none — bare, or ``{collection}_{point id}`` (the forms USS-RS
    ``/v1/hydrate`` resolves). Qdrant point ids are UUIDs or unsigned integers. ``not_found`` is what an unknown id
    gets, so the refusal tells a caller nothing about the id; what was refused is audit-logged."""
    from fastmcp.exceptions import ToolError

    raw = [i for i in ids if isinstance(i, str) and _RAW_POINT_ID.match(i.strip())]
    if raw:
        _audit_error(tool, 404, "not_found", {"refused": "raw point id on the external path", "ids": raw})
        raise ToolError("not_found")


def project(body: Any, collection: str = "", status_code: int = 200, tool: str = "") -> Any:
    """The external shape of a USS-RS response body (step 8). `collection` is the request's, a content-type hint;
    an error status (or an error body with no results) becomes a coarse error, its text audit-logged."""
    is_error_body = isinstance(body, dict) and "error" in body and not any(
        k in body for k in ("results", "ring_0", "nodes", "items"))
    if status_code >= 400 or is_error_body:
        coarse = coarse_error(status_code if status_code >= 400 else 500)
        _audit_error(tool, status_code, coarse, body)
        return {"error": coarse}
    if not isinstance(body, dict):
        return body
    if "ring_0" in body or "rings" in body:
        return _ring(body)
    if "nodes" in body:
        return {"results": [_traverse_row(n) for n in body.get("nodes") or [] if isinstance(n, dict)]}
    if "items" in body:
        return {"results": [_hydrated(i) for i in body.get("items") or [] if isinstance(i, dict)]}
    return {"results": _dedup(_item(r, collection) for r in body.get("results") or [] if isinstance(r, dict))}


def _ring(body: dict) -> dict:
    """Ring 0's hit (plus its context points), then each ring in ring order, then Ring 6, then diagrams and code
    examples — one flat list, ring numbers and grouping dropped."""
    ordered: list[dict] = []
    ring0 = body.get("ring_0") or {}
    for key in ("result", "best_passage", "book"):
        if isinstance(ring0.get(key), dict):
            ordered.append(_item(ring0[key]))
    rings = body.get("rings") or {}
    for ring in sorted(rings, key=lambda k: int(k)):
        ordered += [_item(r) for r in rings[ring] if isinstance(r, dict)]
    theory = body.get("underlying_theory") or {}
    ordered += [_item(t["result"]) for t in theory.get("results") or [] if isinstance(t.get("result"), dict)]
    for extra in ("diagrams", "academic_code_examples"):
        ordered += [_item(r) for r in body.get(extra) or [] if isinstance(r, dict)]
    out: dict = {"results": _dedup(ordered)}
    suggestions = [{"concept": s["concept"]} for s in body.get("suggested_searches") or []
                   if isinstance(s, dict) and isinstance(s.get("concept"), str)]
    if suggestions:
        out["suggested_searches"] = suggestions
        if isinstance(body.get("suggested_searches_heading"), str):
            out["suggested_searches_heading"] = body["suggested_searches_heading"]
    return out


# A trailing page range on a kept heading (BEH-11.11 step 3, v0.257): "(pages 352-363)", "(page 7)", "(pp. 401-420)",
# any case, hyphen or en/em dash — the same rule as USS-RS neutral mode (attribution_policy.rs `without_page_range`).
_TRAILING_PAGE_RANGE = re.compile(r"^(?P<head>.*\S)\s*\((?:pages|page|pp\.|p\.)\s*\d+(?:\s*[-\u2013\u2014]\s*\d+)?\s*\)\s*$",
                                  re.I | re.S)


def _without_page_range(heading: Any) -> Any:
    """The heading without a trailing page range; a page number inside its text, or a heading that is only a range,
    stays as it is."""
    if not isinstance(heading, str):
        return heading
    m = _TRAILING_PAGE_RANGE.match(heading)
    return m.group("head") if m else heading


def _item(result: dict, collection: str = "") -> dict:
    """One result from an EnvelopeResult (fields at top level, the chapter heading in `metadata`) or a hit whose
    fields sit in `payload`."""
    sources = [result.get("payload") or {}, result, result.get("metadata") or {}]
    item: dict = {"id": result.get("id"), "type": _content_type(result, sources, collection)}
    for out_key, names in _KEPT:
        value = next((s[n] for s in sources for n in names if isinstance(s, dict) and s.get(n) is not None), None)
        if value is not None:
            item[out_key] = _without_page_range(value) if out_key == "chapter_title" else value
    tags = next((s["secondary_tags"] for s in sources if isinstance(s, dict) and isinstance(s.get("secondary_tags"), list)), None)
    if tags:
        item["secondary_tags"] = [{k: t[k] for k in _SECONDARY_TAG_KEPT if k in t} for t in tags if isinstance(t, dict)]
    return item


def _content_type(result: dict, sources: list, collection: str) -> str:
    coll = result.get("collection") or collection
    if coll in _TYPE_BY_COLLECTION:
        return _TYPE_BY_COLLECTION[coll]
    granularity = next((s.get("granularity") for s in sources if isinstance(s, dict) and s.get("granularity")), None)
    if granularity:
        return granularity
    payload = result.get("payload") or {}
    if "diagram_type" in payload:
        return "diagram"
    if "language" in payload:
        return "code_example"
    return "chapter" if coll in _TEXT_COLLECTIONS else "reference"


def _traverse_row(node: dict) -> dict:
    """Step 8 / §9 OQ#83 (re-decided v0.248): a traverse row is `id`, `label` plus `depth` only."""
    return {k: node[k] for k in ("id", "label", "depth") if k in node}


def _hydrated(item: dict) -> dict:
    """A hydrate item: its id, content type (USS-RS's `source` label), text plus chapter heading (`title`)."""
    out: dict = {"id": item.get("chunk_id"), "type": item.get("source") or "reference"}
    if item.get("content") is not None:
        out["content"] = item["content"]
    if item.get("title") is not None:
        out["chapter_title"] = _without_page_range(item["title"])
    return out


def _dedup(items) -> list[dict]:
    seen: set = set()
    out: list[dict] = []
    for item in items:
        if item.get("id") in seen:
            continue
        seen.add(item.get("id"))
        out.append(item)
    return out
