"""ETDI-1.0.3139 RED (mcp-gateway, AC-ETDI-1.0.762; f-5 ETDI v0.898): under the suite's own config no test reaches the
live lifecycle daemon. Today every successful dispatch POSTs activity to the hard-coded 127.0.0.1:8079/activity/ and
auto-start POSTs a wake there; 20+ unit files dispatch through MockTransport without stubbing either (found 2026-12-12:
the .3128 backend-up twin posted activity/semantic-search live). Every request here goes to a recording MockTransport,
so the RED itself never reaches :8079."""
from urllib.parse import urlsplit

import httpx
import pytest

import src.tool_dispatcher as td
from src.core.config import Settings
from src.tool_dispatcher import ToolDispatcher

LIVE = ("127.0.0.1", 8079)


def _record(monkeypatch, health_status=503):
    """Route every httpx.AsyncClient the dispatcher module builds (lifecycle client, health probe, shim) to a recorder."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(health_status if request.method == "GET" else 200, json={})

    real = httpx.AsyncClient

    def client(*args, **kwargs):
        kwargs.pop("transport", None)
        return real(*args, transport=httpx.MockTransport(handler), **kwargs)
    monkeypatch.setattr(td.httpx, "AsyncClient", client)
    monkeypatch.setattr(td, "_lifecycle_client", None)
    return seen


def _live(seen):
    return [str(r.url) for r in seen if (urlsplit(str(r.url)).hostname, urlsplit(str(r.url)).port) == LIVE]


async def test_a_successful_dispatch_reports_no_activity_to_the_live_daemon(monkeypatch):
    seen = _record(monkeypatch)
    dispatcher = ToolDispatcher(Settings())
    dispatcher._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"results": []})))
    await dispatcher.dispatch("semantic_search", {"query": "q"})
    assert _live(seen) == []


async def test_auto_start_never_wakes_through_the_live_daemon(monkeypatch):
    seen = _record(monkeypatch)
    dispatcher = ToolDispatcher(Settings())
    await dispatcher._try_auto_start("semantic-search", "http://127.0.0.1:1")
    assert _live(seen) == []


@pytest.mark.real_activity_report
async def test_activity_goes_to_the_configured_lifecycle_url(monkeypatch):
    seen = _record(monkeypatch)
    dispatcher = ToolDispatcher(Settings(LIFECYCLE_ACTIVITY_URL="http://lifecycle.test:9/activity/"))
    dispatcher._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"results": []})))
    await dispatcher.dispatch("semantic_search", {"query": "q"})
    assert [str(r.url) for r in seen if r.url.path.startswith("/activity/")] == ["http://lifecycle.test:9/activity/semantic-search"]


def test_the_native_default_is_the_lifecycle_daemon():
    assert Settings.model_fields["LIFECYCLE_ACTIVITY_URL"].default == "http://127.0.0.1:8079/activity/"
