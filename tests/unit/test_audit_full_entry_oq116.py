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
