"""Suite-wide fixtures."""

import pytest


@pytest.fixture(autouse=True)
def _audit_errors_to_tmp(tmp_path, monkeypatch):
    """Tool-call safety (src.security.tool_errors) audits backend errors to settings.AUDIT_LOG_PATH (logs/audit.jsonl, the running
    gateway's own audit log); no test may write there (ETDI BEH-11.11 step 8, AC-ETDI-1.0.430)."""
    from src.security import tool_errors

    # the writer lives in tool_errors since B1 (a) (v0.275); the dormant external_contract only re-exports it
    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(tmp_path / "audit_errors.jsonl"))


@pytest.fixture(autouse=True)
def _audit_middleware_to_tmp(tmp_path, monkeypatch):
    """AuditMiddleware defaults to logs/audit.jsonl, the running gateway's own audit log; no test may write there
    (2026-11-29: real-app requests from test_app_metrics_wiring wrote 15 entries to it). New instances and ones the
    real app (src.main) has already built both point at tmp_path."""
    import sys

    from src.security.audit import AuditMiddleware

    target = str(tmp_path / "audit_middleware.jsonl")
    original = AuditMiddleware.__init__

    def init(self, app, log_path="logs/audit.jsonl"):
        original(self, app, log_path=target if log_path == "logs/audit.jsonl" else log_path)

    monkeypatch.setattr(AuditMiddleware, "__init__", init)
    main = sys.modules.get("src.main")
    node = getattr(getattr(main, "app", None), "middleware_stack", None)
    while node is not None:
        if isinstance(node, AuditMiddleware):   # the real app's own instance, possibly built in an earlier test
            monkeypatch.setattr(node, "log_path", target)
        node = getattr(node, "app", None)


# ETDI-1.0.3140 (AC-ETDI-1.0.762): no test reaches the live lifecycle daemon (127.0.0.1:8079). The activity endpoint
# points at a refused port for every Settings a test builds (env) and for the import-time singleton, and the
# fire-and-forget activity report is stubbed unless a test is marked real_activity_report (it then records it).
REFUSED_LIFECYCLE_URL = "http://127.0.0.1:1/activity/"


@pytest.fixture(autouse=True)
def _no_live_lifecycle_daemon(request, monkeypatch):
    import src.tool_dispatcher as td
    from src.core import config

    monkeypatch.setenv("MCP_GATEWAY_LIFECYCLE_ACTIVITY_URL", REFUSED_LIFECYCLE_URL)
    monkeypatch.setattr(config.settings, "LIFECYCLE_ACTIVITY_URL", REFUSED_LIFECYCLE_URL)
    if request.node.get_closest_marker("real_activity_report") is None:
        async def no_activity(service_name, activity_url):
            return None
        monkeypatch.setattr(td, "_report_activity", no_activity)
