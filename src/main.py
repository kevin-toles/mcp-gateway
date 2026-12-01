"""FastAPI application entrypoint — WBS-MCP1, MCP7, MCP8.

Provides the main FastAPI app with a ``/health`` endpoint,
request-ID middleware, full middleware chain (AC-8.5), and
the FastMCP SSE/HTTP server mounted at ``/mcp``.

Reference: AC-1.1, AC-1.2, AC-1.5, AC-7.6, AC-8.1, AC-8.5
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response

from src.core.config import Settings
from src.security.credential_masking import CredentialMaskingFilter as _CredentialMaskingFilter

# ASCP.KS.2: Install masking filter on root logger before any log output.
# Filter on the Logger (not per-handler) intercepts records from all children
# regardless of which handlers are attached later by uvicorn or middleware.
_credential_masking_filter = _CredentialMaskingFilter()
logging.getLogger().addFilter(_credential_masking_filter)

from src.ai_platform_metrics import mount_metrics
from src.middleware.metrics import MetricsMiddleware
from src.models.schemas import HealthResponse
from src.security.audit import AuditMiddleware
from src.security.authn import OIDCAuthMiddleware
from src.security.rate_limiter import RateLimitMiddleware

logger = logging.getLogger(__name__)

settings = Settings()

_start_time = time.monotonic()


# ── Lifespan ────────────────────────────────────────────────────────────
# Service start/stop is owned solely by the Rust lifecycle daemon (:8079,
# Option A — HWC GAP-MCP-005). The gateway no longer runs its own idle
# shutdown actuator (the WarmColdActuator module under src/core is unused).

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan (no lifecycle actuators run in the gateway)."""
    yield


app = FastAPI(
    title=settings.SERVICE_NAME,
    version=settings.SERVICE_VERSION,
    lifespan=lifespan,
)


# ── MCP Protocol Server (AC-8.1, AC-8.5) — MOUNTED BEFORE MIDDLEWARE ──────
# SSE streams must not be wrapped by BaseHTTPMiddleware-based wrappers.
# Mount MCP at the router level before add_middleware adds wrapping.

_config_path = Path(__file__).parent.parent / "config" / "tools.yaml"

if _config_path.exists():
    from src.security.output_sanitizer import OutputSanitizer
    from src.server import create_mcp_server
    from src.tool_dispatcher import ToolDispatcher
    from src.tool_registry import ToolRegistry

    _registry = ToolRegistry(_config_path)
    _dispatcher = ToolDispatcher(settings, admin=True)   # the Admin MCP Service: USS-RS internal view
    _sanitizer = OutputSanitizer()
    mcp_server = create_mcp_server(_registry, _dispatcher, _sanitizer)
    app.mount("/mcp", mcp_server.http_app(transport="sse"))
    logger.info("MCP server mounted at /mcp with %d tools", _registry.tool_count)


# ── Middleware chain (AC-8.5) ───────────────────────────────────────────
# Order: RequestID → Auth → RateLimit → [handler] → Audit
# Starlette add_middleware prepends, so LAST added = OUTERMOST.
# We add innermost first:

app.add_middleware(AuditMiddleware, log_path=settings.AUDIT_LOG_PATH)

try:
    import redis.asyncio as aioredis

    _redis_client = aioredis.from_url(settings.REDIS_URL)
except Exception:
    _redis_client = None

app.add_middleware(
    RateLimitMiddleware,
    rpm=settings.RATE_LIMIT_RPM,
    redis_client=_redis_client,
)

app.add_middleware(OIDCAuthMiddleware, settings=settings)

# Platform-standard request metrics (ai_platform_request_total / _duration_seconds), outside auth
# so rejected requests are counted too. GET /mcp/sse is a long-lived stream, so it is not timed;
# MCP tool calls (POST /mcp/messages/) are counted. Served at /metrics with the dispatcher's
# ai_platform_tool_calls_total.
app.add_middleware(
    MetricsMiddleware,
    service_name="mcp-gateway",
    exclude_paths=["/metrics", "/metrics/", "/health", "/health/ready", "/health/live", "/mcp/sse"],
)
mount_metrics(app, service_name="mcp-gateway")


@app.middleware("http")
async def request_id_middleware(request: Request, call_next) -> Response:
    """Assign or preserve a unique request ID on every request (AC-7.6)."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/health")
async def health() -> HealthResponse:
    """Return service health with name, version, status, and uptime."""
    return HealthResponse(
        service=settings.SERVICE_NAME,
        version=settings.SERVICE_VERSION,
        status="healthy",
        uptime_seconds=round(time.monotonic() - _start_time, 2),
    )


@app.get("/api/idle-timeout/status")
async def idle_timeout_status() -> dict:
    """Return idle timeout status for all tracked services."""
    from src.core.idle_timeout import get_tracker
    
    tracker = get_tracker()
    return {
        "services": tracker.get_all_statuses(),
        "default_timeout": tracker.default_timeout,
    }


# ── REST Tools API (LLM-friendly) ─────────────────────────────
# Only mount if MCP was successfully initialized
try:
    from src.tools_rest_api import create_tools_router

    tools_router = create_tools_router(_dispatcher)
    app.include_router(tools_router)
    logger.info("REST tools API mounted at /api/v1/tools")
except NameError:
    logger.warning("_dispatcher not initialized — REST tools API not mounted")
