"""Suite-wide fixtures."""

import pytest


@pytest.fixture(autouse=True)
def _audit_errors_to_tmp(tmp_path, monkeypatch):
    """The external contract audits backend errors to settings.AUDIT_LOG_PATH (logs/audit.jsonl, the running
    gateway's own audit log); no test may write there (ETDI BEH-11.11 step 8, AC-ETDI-1.0.430)."""
    from src.security import external_contract

    monkeypatch.setattr(external_contract, "_audit_log_path", lambda: str(tmp_path / "audit_errors.jsonl"))
