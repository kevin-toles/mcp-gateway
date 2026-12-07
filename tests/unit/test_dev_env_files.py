"""ETDI-1.0.1752 (AC-ETDI-1.0.438), BEH-11.11 step 8 (v0.257): "mcp-gateway authentication is on unless dev turns it off
explicitly (§7 `AUTH_ENABLED`, … "(b). Forgetting should fail safe.")". The AC's test: "the HWC spawn env plus the dev
compose env set it false; a dev tool call still succeeds in both modes".

Settings reads MCP_GATEWAY_AUTH_ENABLED (env_prefix "MCP_GATEWAY_"). Dev compose is docker-compose.platform.yml at the
POC root, outside this repo, read through POC_ROOT (default: this repo's parent) — a deliberate skip when absent. The live
dev gateway is the launchd job com.kevintoles.mcp-gateway, which runs start_launchd.sh, so that script turns it off too.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
POC_ROOT = Path(os.environ.get("POC_ROOT", REPO.parent))


def _env(service: dict) -> dict[str, str]:
    env = service.get("environment") or []
    return dict(e.split("=", 1) for e in env) if isinstance(env, list) else {k: str(v) for k, v in env.items()}


def test_the_dev_compose_turns_gateway_auth_off_explicitly():
    path = POC_ROOT / "docker-compose.platform.yml"
    if not path.exists():
        pytest.skip(f"{path} not present")
    gateway = yaml.safe_load(path.read_text())["services"]["mcp-gateway"]
    assert _env(gateway).get("MCP_GATEWAY_AUTH_ENABLED") == "false", _env(gateway)


def test_the_launchd_dev_start_script_turns_gateway_auth_off_explicitly():
    script = (REPO / "start_launchd.sh").read_text()
    exec_line = next(line for line in script.splitlines() if line.startswith("exec "))
    assert "MCP_GATEWAY_AUTH_ENABLED=false" in exec_line, exec_line
