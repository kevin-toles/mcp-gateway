"""Full audit entries under ETDI §9 OQ#116 (e) (user 2026-12-08; AC-ETDI-1.0.674, tasks .2738-.2743).

Design §9 OQ#116, decision: "full entries keep argument values under a fixed secret-name rule, with the name-rule fix
so max_tokens is not blanked; a 1 MiB cap as a setting (`MCP_GATEWAY_AUDIT_FULL_MAX_BYTES`) plus a truncation marker;
a credential scrubber on values". Every value below is a made-up test value; nothing touches a live log.
"""

import pytest


def _entry():
    from src.security.audit import create_audit_entry

    return create_audit_entry(tenant_id="t", actor_sub="u", tier="admin", source_ip="127.0.0.1",
                              tool="hybrid_search", input_data={"query": "x"}, status="error", status_code=500,
                              latency_ms=1.0)


# ── .2738: the fixed secret-name rule ───────────────────────────────────

_KEPT_NAMES = ("max_tokens", "token_budget", "tokens_consumed", "max_new_tokens", "query", "limit")
_SECRET_NAMES = ("password", "passwd", "api_key", "apiKey", "x-api-key", "access_token", "refreshToken",
                 "Authorization", "client_secret", "private_key", "secret_key", "cookie", "credentials", "token",
                 "secret")


@pytest.mark.parametrize("name", _KEPT_NAMES)
def test_a_non_secret_name_keeps_its_value_in_the_full_entry(name):
    from src.security.audit import make_full

    entry = make_full(_entry(), "error", {name: 512}, None)
    assert entry.input == {name: 512}


@pytest.mark.parametrize("name", _SECRET_NAMES)
def test_a_secret_name_loses_its_value_at_any_depth(name):
    from src.security.audit import make_full

    entry = make_full(_entry(), "error", {"options": [{name: "made-up-value"}]}, None)
    assert entry.input == {"options": [{name: "[REDACTED]"}]}


# ── .2740: the full-entry cap plus truncation marker ────────────────────


def test_the_cap_setting_defaults_to_1_mib_and_reads_the_gateway_env_prefix(monkeypatch):
    from src.core.config import Settings

    monkeypatch.delenv("MCP_GATEWAY_AUDIT_FULL_MAX_BYTES", raising=False)
    assert getattr(Settings(), "AUDIT_FULL_MAX_BYTES", None) == 1048576
    monkeypatch.setenv("MCP_GATEWAY_AUDIT_FULL_MAX_BYTES", "4096")
    assert getattr(Settings(), "AUDIT_FULL_MAX_BYTES", None) == 4096


def _capped(monkeypatch, cap):
    from src.core.config import settings

    monkeypatch.setitem(settings.__dict__, "AUDIT_FULL_MAX_BYTES", cap)


def test_an_entry_over_the_cap_is_cut_to_it_with_a_marker(monkeypatch):
    import hashlib
    import json

    from src.security.audit import make_full

    _capped(monkeypatch, 2000)
    body = {"results": [{"id": f"ch-{i}", "text": "route " * 20} for i in range(60)], "total": 60}
    original = json.dumps(body, separators=(",", ":"), default=str)
    entry = make_full(_entry(), "trace", {"query": "traverse"}, body)
    line = entry.to_json()
    assert len(line.encode()) <= 2000
    marker = entry.result
    assert marker["truncated"] is True
    assert marker["original_bytes"] == len(original.encode())
    assert marker["sha256"] == hashlib.sha256(original.encode()).hexdigest()
    assert original.startswith(marker["kept"]) and marker["kept"]
    assert entry.input == {"query": "traverse"}


def test_an_entry_under_the_cap_is_unchanged(monkeypatch):
    from src.security.audit import make_full

    _capped(monkeypatch, 1048576)
    body = {"results": [{"id": "ch-1", "score": 0.91}], "total": 1}
    entry = make_full(_entry(), "trace", {"query": "REST vs gRPC", "limit": 10}, body)
    assert entry.result == body and entry.input == {"query": "REST vs gRPC", "limit": 10}


def test_the_input_is_cut_too_when_the_result_alone_does_not_bring_it_under(monkeypatch):
    from src.security.audit import make_full

    _capped(monkeypatch, 2000)
    entry = make_full(_entry(), "error", {"code": "x = 1\n" * 2000}, {"error": "boom"})
    assert len(entry.to_json().encode()) <= 2000
    assert entry.input["truncated"] is True
