"""Audit-log sampling (ETDI design v0.323, §9 OQ#113 option (e), user decision; AC-ETDI-1.0.481, tasks .1954–.1961).

Every call writes a summary entry (hashed input plus a key-only summary, as before). A call also writes its full entry
— the arguments with secret-looking values redacted, plus the result body — when it errored or came back empty, when an
Admin caller sets the trace-this-call flag (the ``X-Audit-Trace`` request header), or at the configured random sample
rate (0.0 by default). Monitoring traffic (/health, /metrics) writes no entry, and an empty result is its own outcome.

Every test writes under tmp_path; none touches the live logs/audit.jsonl.
"""

import json

import pytest

_SETTING_ENV = ("MCP_GATEWAY_AUDIT_FULL_SAMPLE_RATE", "MCP_GATEWAY_AUDIT_FULL_ON_ERROR_OR_EMPTY",
                "MCP_GATEWAY_AUDIT_TRACE_ON_REQUEST")


# ── .1954: the settings and their defaults ──────────────────────────────


def test_audit_sampling_settings_default_to_the_decided_values(monkeypatch):
    from src.core.config import Settings

    for name in _SETTING_ENV:
        monkeypatch.delenv(name, raising=False)
    s = Settings()
    assert s.AUDIT_FULL_SAMPLE_RATE == 0.0
    assert s.AUDIT_FULL_ON_ERROR_OR_EMPTY is True
    assert s.AUDIT_TRACE_ON_REQUEST is True


def test_audit_sampling_settings_read_the_gateway_env_prefix(monkeypatch):
    from src.core.config import Settings

    monkeypatch.setenv("MCP_GATEWAY_AUDIT_FULL_SAMPLE_RATE", "0.25")
    monkeypatch.setenv("MCP_GATEWAY_AUDIT_FULL_ON_ERROR_OR_EMPTY", "false")
    monkeypatch.setenv("MCP_GATEWAY_AUDIT_TRACE_ON_REQUEST", "false")
    s = Settings()
    assert s.AUDIT_FULL_SAMPLE_RATE == 0.25
    assert s.AUDIT_FULL_ON_ERROR_OR_EMPTY is False
    assert s.AUDIT_TRACE_ON_REQUEST is False
