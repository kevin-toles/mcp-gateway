"""AuditMiddleware and audit logging — WBS-MCP7 (GREEN).

Provides ``AuditEntry`` dataclass with JSON serialization, SHA-256 input
hashing (no raw secrets), security event logging with severity levels,
``AuditServiceForwarder`` for dispatch to audit-service :8084 with
graceful JSONL fallback, and ``AuditMiddleware`` for JSONL request logging.

Reference: Strategy §7.1 Controls #9, #10, §7.4 AuditRecord,
           §8 COMPLIANCE.AUDIT_LOGGING.COMPREHENSIVE_LOGGING
"""

from __future__ import annotations

import enum
import hashlib
import json
import logging
import random
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiofiles
import httpx
from urllib.parse import parse_qs

_security_logger = logging.getLogger("mcp_gateway.security")
_audit_logger = logging.getLogger("mcp_gateway.audit")

# Paths excluded from audit logging: monitoring traffic (AC-ETDI-1.0.481, v0.323 — /metrics scrapes were 50,109 of the
# live log's 50,850 entries on 2026-11-30)
_EXCLUDED_PATHS: set[str] = {"/health", "/health/", "/metrics", "/metrics/"}
# Every health and readiness probe, served or not (OQ#113: "health checks out of the audit log"): the /health subtree,
# /health/ready and /health/live included
_EXCLUDED_PREFIXES: tuple[str, ...] = ("/health/",)


def is_excluded_path(path: str) -> bool:
    """Whether a request to *path* is monitoring traffic, which writes no audit entry."""
    return path in _EXCLUDED_PATHS or path.startswith(_EXCLUDED_PREFIXES)

# The MCP route: its JSON-RPC POSTs are audited by method plus tool name
_MCP_PREFIX: str = "/mcp"

# Maximum length for input_summary
_MAX_SUMMARY_LEN: int = 200

# ── Sampling (ETDI v0.323, §9 OQ#113 option (e), AC-ETDI-1.0.481) ──────
# The Admin caller's trace-this-call flag: this request header, set to one of the true values. The Client-side service
# (Phase 2) never exposes it.
AUDIT_TRACE_HEADER: str = "x-audit-trace"
_TRUE_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
# Argument names whose values a full entry redacts, at any depth (the summary keeps only key names, AC-7.3).
# ETDI §9 OQ#116 (e): a fixed rule — the name, camelCase split to snake case, is secret when its last part (or the
# whole name) is a secret word, so max_tokens, token_budget and tokens_consumed keep their values.
_SECRET_KEY = re.compile(
    r"(?:^|[_-])(?:pass|passwd|password|secret|token|api[_-]?key|authori[sz]ation|credentials?|cookie|"
    r"private[_-]?key|secret[_-]?key|access[_-]?key)$")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _is_secret_name(name: str) -> bool:
    return bool(_SECRET_KEY.search(_CAMEL.sub("_", name).lower()))
_REDACTED: str = "[REDACTED]"
# A result body's collections, by USS-RS response shape: results (hybrid / search / foundation / scientific), items
# (hydrate), nodes (graph traverse), hits (diagram search), ring_0 plus rings (ring search)
_RESULT_LISTS: tuple[str, ...] = ("results", "items", "nodes", "hits")


# ETDI §9 OQ#116 (e): credential-shaped values are replaced in full entries whatever their key (input and result).
# Order matters: the private-key block and the vendor prefixes run before the generic bearer/JWT shapes.
_CREDENTIAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL)),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}")),
    ("openai_key", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,})")),
    ("gitlab_token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}")),
    ("slack_token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}")),
    ("url_password", re.compile(r"(?<=://)[^\s/:@]+:[^\s/@]+(?=@)")),
)


def scrub(data: Any) -> Any:
    """*data* with every credential-shaped string value replaced by ``[REDACTED:<kind>]``, at any depth."""
    if isinstance(data, str):
        for kind, pattern in _CREDENTIAL_PATTERNS:
            data = pattern.sub(f"[REDACTED:{kind}]", data)
        return data
    if isinstance(data, dict):
        return {k: scrub(v) for k, v in data.items()}
    if isinstance(data, list):
        return [scrub(v) for v in data]
    return data


def redact(data: Any) -> Any:
    """*data* with the value of every secret-looking key replaced by ``[REDACTED]``, at any depth."""
    if isinstance(data, dict):
        return {k: _REDACTED if isinstance(k, str) and _is_secret_name(k) else redact(v) for k, v in data.items()}
    if isinstance(data, list):
        return [redact(v) for v in data]
    return data


def is_empty_result(body: Any) -> bool:
    """True when a result body has a known collection and every collection it has is empty.

    A body of any other shape (no known collection, not a dict) is never empty: only a body that says it found
    nothing counts.
    """
    if not isinstance(body, dict):
        return False
    seen = [body[k] for k in _RESULT_LISTS if k in body]
    if "ring_0" in body or "rings" in body:
        rings = body.get("rings")
        ring_items = list(rings.values()) if isinstance(rings, dict) else [rings] if rings is not None else []
        # ETDI-1.0.3247 (AC-ETDI-1.0.769): the other shelf's Ring 0 hit is a result too
        seen += [body.get("ring_0"), body.get("ring_0_other_shelf"), *ring_items]
    if not seen:
        return False
    return all(v is None or (isinstance(v, (list, dict)) and not v) for v in seen)


def trace_requested(headers: Any) -> bool:
    """Whether the request carries the Admin trace-this-call flag (*headers*: Starlette headers, or the raw ASGI
    headers as a dict of lower-case byte names)."""
    if headers is None:
        return False
    value = headers.get(AUDIT_TRACE_HEADER)
    if value is None and isinstance(headers, dict):
        value = headers.get(AUDIT_TRACE_HEADER.encode())
    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    return isinstance(value, str) and value.strip().lower() in _TRUE_VALUES


def full_entry_reason(*, errored: bool, empty: bool, traced: bool) -> str | None:
    """Why this call also writes its full entry — "error", "empty", "trace" or "sample" — or None for a summary only.

    The settings are read when the call ends, so a change applies to the next call.
    """
    from src.core.config import settings

    if settings.AUDIT_FULL_ON_ERROR_OR_EMPTY and errored:
        return "error"
    if settings.AUDIT_FULL_ON_ERROR_OR_EMPTY and empty:
        return "empty"
    if settings.AUDIT_TRACE_ON_REQUEST and traced:
        return "trace"
    rate = settings.AUDIT_FULL_SAMPLE_RATE
    if rate > 0 and random.random() < rate:
        return "sample"
    return None


def make_full(entry: "AuditEntry", reason: str, input_data: Any, result: Any) -> "AuditEntry":
    """Turn a summary entry into its full entry: the arguments (secret values redacted) and the result body."""
    entry.full = True
    entry.full_reason = reason
    entry.input = scrub(redact(input_data)) if input_data is not None else None
    entry.result = scrub(result)
    return _cap(entry)


def _json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), default=str)


def _marker(value: Any, room: int) -> dict:
    """*value* replaced by a truncation marker of at most *room* JSON bytes where it can be: the original size, the
    SHA-256 of the whole original, and as much of its JSON text as fits (ETDI §9 OQ#116 (e))."""
    text = _json(value)
    raw = text.encode()
    marker = {"truncated": True, "original_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "kept": ""}
    n = max(0, room - len(_json(marker).encode()))
    while n > 0:
        marker["kept"] = text[:n]
        over = len(_json(marker).encode()) - room
        if over <= 0:
            break
        n -= max(1, over)
    else:
        marker["kept"] = ""
    return marker


def _cap(entry: "AuditEntry") -> "AuditEntry":
    """Cut a full entry larger than ``AUDIT_FULL_MAX_BYTES`` to the cap: the result first, then the input."""
    from src.core.config import settings

    cap = settings.AUDIT_FULL_MAX_BYTES
    size = len(entry.to_json().encode())
    for name in ("result", "input"):
        if size <= cap:
            break
        value = getattr(entry, name)
        if value is None:
            continue
        room = len(_json(value).encode()) - (size - cap)
        setattr(entry, name, _marker(value, room))
        size = len(entry.to_json().encode())
    return entry


# ── SecuritySeverity ────────────────────────────────────────────────────


class SecuritySeverity(enum.Enum):
    """Severity levels for security events (AC-7.5)."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# ── hash_input ──────────────────────────────────────────────────────────


def hash_input(data: dict) -> str:
    """SHA-256 hex digest of *data* (AC-7.3 — no raw input in logs)."""
    canonical = json.dumps(data, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _truncate_summary(data: dict) -> str:
    """Produce a truncated human-readable summary of input data.

    Only includes keys (not values) to avoid leaking secrets (AC-7.3).
    """
    keys = list(data.keys())
    raw = f"keys={keys}"
    if len(raw) > _MAX_SUMMARY_LEN:
        return raw[: _MAX_SUMMARY_LEN - 3] + "..."
    return raw


# ── AuditEntry ──────────────────────────────────────────────────────────


@dataclass
class AuditEntry:
    """Structured audit record matching strategy §7.4 AuditRecord (AC-7.8)."""

    # Who
    tenant_id: str = ""
    actor_sub: str = ""
    tier: str = ""
    source_ip: str = ""

    # What
    tool: str = ""
    input_hash: str = ""
    input_summary: str = ""

    # When
    timestamp: str = ""
    latency_ms: float = 0.0

    # Outcome
    status: str = ""
    status_code: int = 0
    error_code: str | None = None
    tokens_consumed: int = 0

    # Provenance
    request_id: str = ""
    parent_request_id: str | None = None
    agent_depth: int = 0

    # Security
    security_flags: list[str] = field(default_factory=list)

    # A backend error's own text, kept here and never sent to the agent (ETDI BEH-11.11 step 8, v0.252)
    error_detail: str | None = None

    # AC-ETDI-1.0.451 (v0.266): an MCP call's HTTP "accepted" entry and its outcome entry join on these two
    mcp_session_id: str | None = None
    jsonrpc_id: str | None = None

    # AC-ETDI-1.0.481 (v0.323): a full entry adds why, the arguments (secret values redacted) and the result body.
    # A summary entry carries only ``full: false``; the other three are left out of its JSON.
    full: bool = False
    full_reason: str | None = None
    input: Any = None
    result: Any = None

    def to_json(self) -> str:
        """Serialize to a single-line JSON string (JSONL-safe)."""
        data = asdict(self)
        if not self.full:
            for key in _FULL_ONLY:
                data.pop(key)
        return json.dumps(data, separators=(",", ":"), default=str)


_FULL_ONLY: tuple[str, ...] = ("full_reason", "input", "result")



@dataclass
class AuditContext:
    """Provenance and security context for audit entries.

    Groups tracing/provenance parameters to reduce function parameter count.
    """

    request_id: str = ""
    parent_request_id: str | None = None
    agent_depth: int = 0
    security_flags: list[str] = field(default_factory=list)


def create_audit_entry(
    *,
    tenant_id: str,
    actor_sub: str,
    tier: str,
    source_ip: str,
    tool: str,
    input_data: dict,
    status: str,
    status_code: int,
    latency_ms: float,
    error_code: str | None = None,
    tokens_consumed: int = 0,
    context: AuditContext | None = None,
    request_id: str | None = None,
    parent_request_id: str | None = None,
    agent_depth: int | None = None,
    security_flags: list[str] | None = None,
    mcp_session_id: str | None = None,
    jsonrpc_id: str | None = None,
) -> AuditEntry:
    """Factory for ``AuditEntry`` with auto-hashing and timestamp."""
    ctx = context or AuditContext()
    return AuditEntry(
        tenant_id=tenant_id,
        actor_sub=actor_sub,
        tier=tier,
        source_ip=source_ip,
        tool=tool,
        input_hash=hash_input(input_data),
        input_summary=_truncate_summary(input_data),
        timestamp=datetime.now(UTC).isoformat(),
        latency_ms=latency_ms,
        status=status,
        status_code=status_code,
        error_code=error_code,
        tokens_consumed=tokens_consumed,
        # AC-ETDI-1.0.451: never "" — an entry with no id from its caller gets its own
        request_id=(request_id if request_id is not None else ctx.request_id) or uuid.uuid4().hex,
        parent_request_id=parent_request_id if parent_request_id is not None else ctx.parent_request_id,
        agent_depth=agent_depth if agent_depth is not None else ctx.agent_depth,
        security_flags=security_flags if security_flags is not None else ctx.security_flags,
        mcp_session_id=mcp_session_id,
        jsonrpc_id=jsonrpc_id,
    )


# ── Security event logging ──────────────────────────────────────────────


def log_security_event(
    event_type: str,
    severity: SecuritySeverity,
    detail: str,
    request_id: str = "",
) -> None:
    """Log a security event with severity (AC-7.5).

    CRITICAL severity logs at ERROR level; others at WARNING.
    """
    msg = f"SECURITY_EVENT event={event_type} severity={severity.value} detail='{detail}' request_id={request_id}"
    if severity == SecuritySeverity.CRITICAL:
        _security_logger.error(msg)
    else:
        _security_logger.warning(msg)


# ── AuditServiceForwarder ──────────────────────────────────────────────


class AuditServiceForwarder:
    """Forward audit entries to centralized audit-service (AC-7.7)."""

    def __init__(
        self,
        audit_service_url: str = "http://localhost:8084",
        fallback_path: str = "logs/audit_fallback.jsonl",
    ) -> None:
        self.audit_service_url = audit_service_url.rstrip("/")
        self.fallback_path = fallback_path

    async def forward(self, entry: AuditEntry) -> None:
        """POST entry to audit-service; fall back to JSONL on failure."""
        try:
            async with httpx.AsyncClient() as client:
                await client.post(
                    f"{self.audit_service_url}/audit/entries",
                    content=entry.to_json(),
                    headers={"Content-Type": "application/json"},
                    timeout=5.0,
                )
        except Exception:
            _audit_logger.warning("Audit-service unavailable — writing to fallback JSONL")
            await self._write_fallback(entry)

    async def _write_fallback(self, entry: AuditEntry) -> None:
        """Append entry to local JSONL fallback file."""
        path = Path(self.fallback_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        async with aiofiles.open(path, "a") as f:
            await f.write(entry.to_json() + "\n")


async def _read_jsonrpc(receive: Any, path: str) -> tuple[Any, str, dict, str | None]:
    """Buffer a request body, returning a receive that replays it plus the audited tool label and input.

    ``tools/call`` → ``mcp:tools/call:<name>`` with its ``arguments``; another JSON-RPC method → ``mcp:<method>`` with
    its ``params``; a body that is not JSON-RPC → the path with no input. Last, the message's JSON-RPC id (as a
    string; None for a notification or a non-JSON-RPC body).
    """
    chunks: list[bytes] = []
    while True:
        message = await receive()
        if message["type"] != "http.request":
            break
        chunks.append(message.get("body", b""))
        if not message.get("more_body", False):
            break
    body = b"".join(chunks)
    replayed = False

    async def replay() -> Any:
        nonlocal replayed
        if not replayed:
            replayed = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await receive()

    tool, input_data = path, {}
    try:
        rpc = json.loads(body)
    except ValueError:
        return replay, tool, input_data, None
    rpc_id = str(rpc["id"]) if isinstance(rpc, dict) and rpc.get("id") is not None else None
    if isinstance(rpc, dict) and isinstance(rpc.get("method"), str):
        params = rpc.get("params") if isinstance(rpc.get("params"), dict) else {}
        if rpc["method"] == "tools/call":
            tool = f"mcp:tools/call:{params.get('name', '')}"
            input_data = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        else:
            tool, input_data = f"mcp:{rpc['method']}", params
    return replay, tool, input_data, rpc_id


def _state_value(state: Any, name: str) -> Any:
    """``request.state.<name>`` as a route left it (Starlette keeps request.state in scope["state"] as a dict)."""
    return state.get(name) if isinstance(state, dict) else getattr(state, name, None)


# ── AuditMiddleware ─────────────────────────────────────────────────────


class AuditMiddleware:
    """Logs every non-health request as a JSONL audit entry (AC-7.1, AC-7.2).

    Raw ASGI implementation avoids BaseHTTPMiddleware anyio buffer wrapping
    that breaks SSE streams under Starlette 0.52+.
    """

    def __init__(self, app: Any, log_path: str = "logs/audit.jsonl") -> None:
        self.app = app
        self.log_path = log_path

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if is_excluded_path(path):
            await self.app(scope, receive, send)
            return

        # An MCP tool call is a JSON-RPC POST to /mcp/messages/: read its body once, replay it to the app, and
        # audit the method plus tool name (arguments hashed, AC-7.3). The SSE stream (GET) passes untouched and is
        # audited when it closes; this middleware is raw ASGI, so streaming is unaffected.
        tool, input_data, rpc_id, mcp_session = path, None, None, None
        if path.startswith(_MCP_PREFIX) and scope.get("method") == "POST":
            receive, tool, input_data, rpc_id = await _read_jsonrpc(receive, path)
            mcp_session = (parse_qs(scope.get("query_string", b"").decode()).get("session_id") or [None])[0]

        # AC-ETDI-1.0.451: every entry carries a non-empty request id; the request's id is set for everything it runs,
        # so the REST route's detail and outcome entries join this one
        from src.security import tool_errors

        request_id = uuid.uuid4().hex
        id_token = tool_errors._CALL_REQUEST_ID.set(request_id)
        start = time.monotonic()
        status_code = 500

        async def send_wrapper(message: Any) -> None:
            nonlocal status_code, request_id
            if message["type"] == "http.response.start":
                status_code = message.get("status", 500)
                for name, value in message.get("headers", []):
                    if name.lower() == b"x-request-id" and value:
                        request_id = value.decode()
                        break
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            tool_errors._CALL_REQUEST_ID.reset(id_token)
        latency_ms = (time.monotonic() - start) * 1000

        header_dict = {name.lower(): value for name, value in scope.get("headers", [])}
        client = scope.get("client")
        source_ip = client[0] if client else "unknown"
        query_string = scope.get("query_string", b"").decode()
        query_params = input_data if input_data is not None else {k: v[0] for k, v in parse_qs(query_string).items()}
        # Starlette keeps request.state in scope["state"] as a dict (OIDCAuthMiddleware sets request.state.auth)
        state = scope.get("state")
        auth = state.get("auth") if isinstance(state, dict) else getattr(state, "auth", None)
        # AC-ETDI-1.0.451: the outcome is the real result. A route that answers 200 around a failed backend call (the
        # REST tools wrapper) reports the backend's status in request.state.audit_status_code. Over SSE an MCP tools/call
        # POST is answered 202 before the tool runs, so it is "accepted"; FastMCP's audit middleware
        # (tool_errors.validation_error_middleware) writes the call's real outcome.
        reported = state.get("audit_status_code") if isinstance(state, dict) else getattr(state, "audit_status_code", None)
        if isinstance(reported, int):
            status_code = reported
        result = _state_value(state, "audit_result")
        if tool.startswith("mcp:tools/call:") and status_code == 202:
            outcome = "accepted"
        elif status_code >= 400:
            outcome = "error"
        else:   # AC-ETDI-1.0.481: a result that found nothing is its own outcome
            outcome = "empty" if is_empty_result(result) else "success"

        entry = create_audit_entry(
            tenant_id=header_dict.get(b"x-tenant-id", b"anonymous").decode(),
            actor_sub=getattr(auth, "sub", "anonymous"),
            tier=getattr(auth, "tier", "unknown"),
            source_ip=source_ip,
            tool=tool,
            input_data=query_params,
            status=outcome,
            status_code=status_code,
            latency_ms=round(latency_ms, 2),
            context=AuditContext(request_id=request_id),
            mcp_session_id=mcp_session,
            jsonrpc_id=rpc_id,
        )
        # AC-ETDI-1.0.481: the full entry. An MCP POST is only "accepted" here; its outcome entry
        # (tool_errors._audit_outcome) is the call's own and decides that call's full entry.
        if outcome != "accepted":
            reason = full_entry_reason(errored=outcome == "error", empty=outcome == "empty",
                                       traced=trace_requested(header_dict))
            if reason:
                full_input = _state_value(state, "audit_input")
                make_full(entry, reason, full_input if full_input is not None else query_params, result)

        log_path = Path(self.log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiofiles.open(log_path, "a") as f:
            await f.write(entry.to_json() + "\n")
