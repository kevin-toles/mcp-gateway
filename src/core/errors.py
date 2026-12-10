"""Structured error responses — WBS-MCP2 (errors), MCP7 (full implementation).

Custom exception hierarchy for the mcp-gateway service.
MCP2 introduces BackendUnavailableError and ToolTimeoutError.
MCP7 adds StructuredErrorResponse and ResourceExhaustedError.
"""

from fastmcp.exceptions import ToolError
from pydantic import BaseModel


class MCPGatewayError(Exception):
    """Base exception for all mcp-gateway errors."""


def refusal_code(body: object) -> str | None:
    """The error code of a backend's deliberate refusal body, or None (AC-ETDI-1.0.712).

    A refusal is a JSON object naming its error with a non-empty string ``code`` (SAS intake errors:
    ``{"code": "intake_disabled", "error": "<reason>"}``). A bare ``{"error": "unavailable"}`` is not one: a 503 saying
    only that is a transient outage and stays retried (test_circuit_breaker test_retries_on_503).
    """
    if not isinstance(body, dict):
        return None
    value = body.get("code")
    return value if isinstance(value, str) and value.strip() else None


class BackendRefusalError(ToolError):
    """A backend answered with a deliberate refusal (AC-ETDI-1.0.712): the MCP call fails (is_error) carrying the
    refusal's code plus reason, while the REST tools route answers with the backend's own status plus body
    (AC-ETDI-1.0.465). Never raised for a transport failure: that stays BackendUnavailableError."""

    def __init__(self, status_code: int, body: dict) -> None:
        self.status_code = status_code
        self.body = body
        self.code = refusal_code(body) or "error"
        reason = body.get("error") if isinstance(body.get("error"), str) and body.get("error") != self.code else ""
        super().__init__(f"{self.code}: {reason}" if reason else self.code)


class BackendUnavailableError(MCPGatewayError):
    """Raised when an HTTP connection to a backend service fails.

    Reference: AC-2.4 — Connection errors raise BackendUnavailableError
    with service name.
    """

    def __init__(self, service_name: str, detail: str = "") -> None:
        self.service_name = service_name
        self.detail = detail
        msg = f"Backend unavailable: {service_name}"
        if detail:
            msg += f" — {detail}"
        super().__init__(msg)


class ToolTimeoutError(MCPGatewayError):
    """Raised when a tool dispatch exceeds its configured timeout.

    Reference: AC-2.5 — Timeout errors raise ToolTimeoutError with
    tool name and timeout value.
    """

    def __init__(self, tool_name: str, timeout_seconds: float) -> None:
        self.tool_name = tool_name
        self.timeout_seconds = timeout_seconds
        super().__init__(f"Tool '{tool_name}' timed out after {timeout_seconds}s")


class CircuitOpenError(MCPGatewayError):
    """Raised when a circuit breaker is open and the call is rejected.

    Reference: C-5 — Circuit breaker rejects calls to unhealthy backends
    to prevent cascading failures.
    """

    def __init__(self, backend_name: str, retry_after: float) -> None:
        self.backend_name = backend_name
        self.retry_after = max(0.0, retry_after)
        super().__init__(f"Circuit open for '{backend_name}' — retry after {self.retry_after:.1f}s")


class ResourceExhaustedError(MCPGatewayError):
    """Raised when a resource budget is exceeded.

    Reference: AC-6.4 — Token budget, tool call count, or memory limit exceeded.
    """

    def __init__(self, resource: str, detail: str = "") -> None:
        self.resource = resource
        self.detail = detail
        msg = f"Resource exhausted: {resource}"
        if detail:
            msg += f" — {detail}"
        super().__init__(msg)


class UnsupportedCapabilityError(MCPGatewayError, ToolError):
    """A call asked for a capability the platform does not offer — refused, never ignored, never retried.

    ETDI §9 OQ#118 (c) (AC-ETDI-1.0.668, user 2026-12-08): the difficulty and Bloom-tier search controls are retired;
    every entry point that took ``difficulty``, ``bloom_tier_filter`` or ``bloom_tier_boost`` refuses it with this one
    named error. ``code`` is ``unsupported_capability``, ``http_status`` 400, ``retryable`` False; the message is
    ``src.security.tool_errors.unsupported_capability_text``, the same words on every entry point. A ToolError, so an
    MCP call that raises it fails (is_error) with the message as its text.
    """

    code = "unsupported_capability"
    http_status = 400
    retryable = False

    def __init__(self, parameter: str, message: str) -> None:
        self.parameter = parameter
        super().__init__(message)


class StructuredErrorResponse(BaseModel):
    """Structured error response — AC-7.4.

    Returns ``{"error": str, "code": str, "request_id": str}`` — no stack traces.
    """

    error: str
    code: str
    request_id: str

    @classmethod
    def from_exception(cls, exc: Exception, request_id: str) -> "StructuredErrorResponse":
        """Create from an exception, mapping to machine-readable codes.

        Never leaks internal details for unhandled exceptions.
        """
        if isinstance(exc, CircuitOpenError):
            return cls(
                error=str(exc),
                code="CIRCUIT_OPEN",
                request_id=request_id,
            )
        if isinstance(exc, BackendUnavailableError):
            return cls(
                error=str(exc),
                code="BACKEND_UNAVAILABLE",
                request_id=request_id,
            )
        if isinstance(exc, ToolTimeoutError):
            return cls(
                error=str(exc),
                code="TOOL_TIMEOUT",
                request_id=request_id,
            )
        if isinstance(exc, ResourceExhaustedError):
            return cls(
                error=str(exc),
                code="RESOURCE_EXHAUSTED",
                request_id=request_id,
            )
        if isinstance(exc, MCPGatewayError):
            return cls(
                error=str(exc),
                code="GATEWAY_ERROR",
                request_id=request_id,
            )
        # Unhandled — never expose internal details
        return cls(
            error="An internal error occurred",
            code="INTERNAL_ERROR",
            request_id=request_id,
        )
