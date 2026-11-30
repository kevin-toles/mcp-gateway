"""The MCP route is audited and rate-limited like every other route (bug fix, user 2026-11-29; ETDI v0.248 BEH-11.11
step 10: mcp-gateway "rate-limits requests (`RateLimitMiddleware`, `RATE_LIMIT_RPM`, existing)").

AuditMiddleware and RateLimitMiddleware skipped every path starting with "/mcp", so agent tool calls (JSON-RPC
`tools/call` POSTs to /mcp/messages/) were neither audited nor counted. Both middlewares are raw ASGI, so the
BaseHTTPMiddleware streaming concern behind the skip does not apply.

Shape: src/main.py's stack — OIDCAuthMiddleware (outermost) → RateLimitMiddleware → AuditMiddleware — around a real
FastMCP SSE app mounted at /mcp, served by uvicorn (an SSE stream never ends under TestClient). Tokens are the
test_authn RS256 test tokens; the rate limiter's count is read from its own X-RateLimit-* headers.
"""

import json
import socket
import threading
import time
from unittest.mock import AsyncMock, patch

import fakeredis.aioredis
import httpx
import pytest
import uvicorn

from src.core.config import Settings
from src.security.audit import AuditMiddleware
from src.security.authn import OIDCAuthMiddleware
from src.security.rate_limiter import RateLimitMiddleware
from tests.unit.security.test_authn import AUDIENCE, ISSUER, JWKS_RESPONSE, _make_token


def _app(log_path, rpm):
    from fastapi import FastAPI
    from fastmcp import FastMCP

    mcp = FastMCP("audit-rate-test")

    @mcp.tool()
    def ping() -> str:
        return "pong"

    app = FastAPI()
    app.mount("/mcp", mcp.http_app(transport="sse"))
    app.add_middleware(AuditMiddleware, log_path=str(log_path))
    app.add_middleware(RateLimitMiddleware, rpm=rpm, redis_client=fakeredis.aioredis.FakeRedis())
    app.add_middleware(OIDCAuthMiddleware, settings=Settings(
        AUTH_ENABLED=True, OIDC_JWKS_URL="https://auth.example.com/.well-known/jwks.json",
        OIDC_ISSUER=ISSUER, OIDC_AUDIENCE=AUDIENCE))
    return app


@pytest.fixture
def serve():
    servers = []

    def _serve(app):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, lifespan="off", log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.started
        servers.append((server, thread))
        return f"http://127.0.0.1:{port}"

    with patch("src.security.authn._fetch_jwks", new_callable=AsyncMock, return_value=JWKS_RESPONSE):
        yield _serve
    for server, thread in servers:
        server.should_exit = True
        thread.join(timeout=10)


def _tool_call(base, auth):
    """Open the SSE session, POST one JSON-RPC tools/call to its messages URL, then close the stream.
    Returns (SSE response headers, POST response)."""
    with httpx.stream("GET", f"{base}/mcp/sse", headers=auth, timeout=10) as sse:
        assert sse.status_code == 200 and sse.headers["content-type"].startswith("text/event-stream")
        lines = sse.iter_lines()
        endpoint = next(line for line in lines if line.startswith("data:"))[len("data: "):]
        post = httpx.post(f"{base}{endpoint}", headers=auth, timeout=10, json={
            "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "ping", "arguments": {"q": "x"}}})
        return sse.headers, post


def _entries(log_path, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if log_path.exists() and log_path.read_text().strip():
            return [json.loads(line) for line in log_path.read_text().strip().splitlines()]
        time.sleep(0.05)
    return []


class TestMcpToolCallsAreAudited:
    def test_an_authenticated_tool_call_writes_an_audit_entry_naming_the_tool(self, serve, tmp_path):
        log = tmp_path / "audit.jsonl"
        base = serve(_app(log, rpm=100))
        _, post = _tool_call(base, {"Authorization": f"Bearer {_make_token()}"})
        assert post.status_code == 202
        calls = [e for e in _entries(log) if e["tool"] == "mcp:tools/call:ping"]
        assert len(calls) == 1, _entries(log)
        call = calls[0]
        assert (call["actor_sub"], call["tier"], call["status_code"]) == ("user-42", "gold", 202)
        assert "x" not in json.dumps(call["input_hash"]) and len(call["input_hash"]) == 64, "arguments hashed, not raw"

    def test_the_sse_stream_itself_is_audited_once_it_closes(self, serve, tmp_path):
        log = tmp_path / "audit.jsonl"
        base = serve(_app(log, rpm=100))
        _tool_call(base, {"Authorization": f"Bearer {_make_token()}"})
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not any(e["tool"] == "/mcp/sse" for e in _entries(log)):
            time.sleep(0.05)
        assert [e["status_code"] for e in _entries(log) if e["tool"] == "/mcp/sse"] == [200]


class TestMcpToolCallsAreRateLimited:
    def test_the_stream_and_each_tool_call_are_counted(self, serve, tmp_path):
        base = serve(_app(tmp_path / "audit.jsonl", rpm=5))
        sse_headers, post = _tool_call(base, {"Authorization": f"Bearer {_make_token()}", "X-Tenant-ID": "t-1"})
        assert (sse_headers["x-ratelimit-limit"], sse_headers["x-ratelimit-remaining"]) == ("5", "4")
        assert post.headers["x-ratelimit-remaining"] == "3"

    def test_a_tool_call_over_the_limit_is_refused_with_429(self, serve, tmp_path):
        base = serve(_app(tmp_path / "audit.jsonl", rpm=1))
        _, post = _tool_call(base, {"Authorization": f"Bearer {_make_token()}", "X-Tenant-ID": "t-2"})
        assert post.status_code == 429
        assert "retry-after" in post.headers
