"""No test writes the running gateway's own audit log (logs/audit.jsonl).

2026-11-29: test_app_metrics_wiring sent requests through the real app (src.main) from the live checkout, and its
AuditMiddleware appended 15 anonymous entries (/metrics/, /api/idle-timeout/status, /api/v1/tools/no_such_tool_…) to
the live log. tests/conftest.py now points every AuditMiddleware at tmp_path, already-built ones included. Checked
without writing: /health is not audited, so the request below only builds the middleware stack.
"""

from pathlib import Path

from fastapi.testclient import TestClient


def _audit_middlewares(app) -> list:
    from src.security.audit import AuditMiddleware

    found, node = [], app.middleware_stack
    while node is not None:
        if isinstance(node, AuditMiddleware):
            found.append(node)
        node = getattr(node, "app", None)
    return found


def test_the_real_apps_audit_middleware_writes_under_tmp_path(tmp_path, monkeypatch):
    import src.main

    monkeypatch.setattr(src.main.settings, "AUTH_ENABLED", False)
    TestClient(src.main.app).get("/health")
    [audit] = _audit_middlewares(src.main.app)
    assert Path(audit.log_path).is_relative_to(tmp_path), audit.log_path
