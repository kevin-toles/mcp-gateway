"""ETDI-1.0.3240 (AC-ETDI-1.0.764 rollout step 1, f-5 v1.059): USS-RS gets its Neo4j credential from a gitignored env
file through scripts/uss_neo4j_env.sh, never from a tracked file.

Live USS runs under the launchd job com.kevintoles.unified-search-rs (semantic-search is runtime "auto": HWC never
spawns it natively). Since .3121/.3122 uss-server refuses to start without NEO4J_PASSWORD, and that plist sets only
PATH and PORT. The wrapper is what the plist (notes folder, applied in the landing window) and the services.toml
spawn both run: `sh uss_neo4j_env.sh <envfile> -- <command…>`.

Contract (f-5 v1.059 stipulations 1 and 5):
- the env file is parsed, never sourced as shell; only NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD are passed on;
- a missing file or a blank NEO4J_PASSWORD refuses with exit 78 (EX_CONFIG), naming the file and the setting, and
  the command never runs;
- no output line carries the password.

In-process only: a scratch env file and a fake command that records which NEO4J_* names it received and whether the
password matched — it never writes the value. The values are fake."""
from __future__ import annotations

import os
import re
import secrets
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
WRAPPER = REPO / "scripts" / "uss_neo4j_env.sh"
ENV_FILE_REL = "mcp-gateway/config/uss-neo4j.env"
NAMES = ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD")


@pytest.fixture
def fake_cmd(tmp_path: Path) -> tuple[list[str], Path]:
    """A command that writes the NEO4J_* names it received, and whether NEO4J_PASSWORD equals $EXPECTED_PASSWORD
    (passed through a side channel file, never printed), to report.txt."""
    report = tmp_path / "report.txt"
    script = tmp_path / "fake_uss.py"
    script.write_text(
        "import os, sys\n"
        "expected = open(sys.argv[1]).read()\n"
        "names = sorted(k for k in os.environ if k.startswith('NEO4J_'))\n"
        "match = os.environ.get('NEO4J_PASSWORD') == expected\n"
        f"open({str(report)!r}, 'w').write(' '.join(names) + '\\n' + ('match' if match else 'nomatch') + '\\n')\n"
    )
    return [sys.executable, "-I", str(script)], report


def _run(env_file: Path, cmd: list[str], extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("NEO4J_")}
    env.update(extra_env or {})
    return subprocess.run(["/bin/sh", str(WRAPPER), str(env_file), "--", *cmd], capture_output=True, text=True,
                          env=env, timeout=30)


def _write_env(tmp_path: Path, body: str) -> Path:
    f = tmp_path / "uss-neo4j.env"
    f.write_text(body)
    return f


def _expect(tmp_path: Path, password: str) -> Path:
    p = tmp_path / "expected"
    p.write_text(password)
    return p


def test_the_wrapper_is_tracked_and_runnable_by_sh() -> None:
    assert WRAPPER.is_file(), f"{WRAPPER} missing"


def test_it_passes_exactly_the_three_names_and_the_password_reaches_the_command(tmp_path, fake_cmd) -> None:
    cmd, report = fake_cmd
    pw = "fake-" + secrets.token_hex(8)
    env_file = _write_env(tmp_path, f"# comment\nNEO4J_URI=bolt://127.0.0.1:1\nNEO4J_USER=neo4j\nNEO4J_PASSWORD={pw}\n"
                                    "NEO4J_EXTRA=x\nPATH=/nowhere\nOTHER=1\n")
    r = _run(env_file, [*cmd, str(_expect(tmp_path, pw))])
    assert r.returncode == 0, r.stderr
    names, match = report.read_text().split("\n")[:2]
    assert names.split() == sorted(NAMES), f"names passed on: {names}"
    assert match == "match", "NEO4J_PASSWORD did not reach the command unchanged"
    assert pw not in r.stdout + r.stderr


def test_quoted_values_lose_their_quotes(tmp_path, fake_cmd) -> None:
    cmd, report = fake_cmd
    pw = "fake-" + secrets.token_hex(8)
    env_file = _write_env(tmp_path, f'NEO4J_URI="bolt://127.0.0.1:1"\nNEO4J_USER=\'neo4j\'\nNEO4J_PASSWORD="{pw}"\n')
    r = _run(env_file, [*cmd, str(_expect(tmp_path, pw))])
    assert r.returncode == 0, r.stderr
    assert report.read_text().split("\n")[1] == "match"


def test_the_file_is_parsed_never_sourced(tmp_path, fake_cmd) -> None:
    cmd, report = fake_cmd
    marker = tmp_path / "sourced"
    pw = "fake-" + secrets.token_hex(8)
    env_file = _write_env(tmp_path, f"touch {marker}\nNEO4J_USER=$(touch {marker})\nNEO4J_URI=bolt://127.0.0.1:1\n"
                                    f"NEO4J_PASSWORD={pw}\n")
    r = _run(env_file, [*cmd, str(_expect(tmp_path, pw))])
    assert not marker.exists(), "the env file was executed as shell"
    assert r.returncode == 0, r.stderr


def test_inherited_neo4j_settings_are_not_passed_on(tmp_path, fake_cmd) -> None:
    cmd, report = fake_cmd
    pw = "fake-" + secrets.token_hex(8)
    env_file = _write_env(tmp_path, f"NEO4J_URI=bolt://127.0.0.1:1\nNEO4J_USER=neo4j\nNEO4J_PASSWORD={pw}\n")
    r = _run(env_file, [*cmd, str(_expect(tmp_path, pw))], {"NEO4J_AUTH": "neo4j/x", "NEO4J_PASSWORD": "inherited"})
    assert r.returncode == 0, r.stderr
    names, match = report.read_text().split("\n")[:2]
    assert names.split() == sorted(NAMES) and match == "match", names


def test_a_missing_env_file_refuses_naming_the_file_and_the_setting(tmp_path, fake_cmd) -> None:
    cmd, report = fake_cmd
    missing = tmp_path / "absent.env"
    r = _run(missing, [*cmd, str(_expect(tmp_path, "x"))])
    assert r.returncode == 78, f"rc={r.returncode} stderr={r.stderr}"
    assert str(missing) in r.stderr and "NEO4J_PASSWORD" in r.stderr, r.stderr
    assert not report.exists(), "the command ran without the env file"


@pytest.mark.parametrize("line", ["NEO4J_PASSWORD=", "NEO4J_PASSWORD=   ", 'NEO4J_PASSWORD=""', ""])
def test_a_blank_or_absent_password_refuses_naming_the_file_and_the_setting(tmp_path, fake_cmd, line) -> None:
    cmd, report = fake_cmd
    env_file = _write_env(tmp_path, f"NEO4J_URI=bolt://127.0.0.1:1\nNEO4J_USER=neo4j\n{line}\n")
    r = _run(env_file, [*cmd, str(_expect(tmp_path, "x"))])
    assert r.returncode == 78, f"rc={r.returncode} stderr={r.stderr}"
    assert str(env_file) in r.stderr and "NEO4J_PASSWORD" in r.stderr, r.stderr
    assert not report.exists(), "the command ran without a password"


def test_no_output_carries_the_password_even_when_the_command_fails(tmp_path) -> None:
    pw = "fake-" + secrets.token_hex(8)
    env_file = _write_env(tmp_path, f"NEO4J_URI=bolt://127.0.0.1:1\nNEO4J_USER=neo4j\nNEO4J_PASSWORD={pw}\n")
    r = _run(env_file, ["/bin/sh", "-c", "exit 3"])
    assert r.returncode == 3, "the wrapper must exec the command (its exit code is the command's)"
    assert pw not in r.stdout + r.stderr
    assert not re.search(r"set -x|\+ NEO4J", WRAPPER.read_text()), "the wrapper must never trace its assignments"


def _semantic_search_spawn() -> str:
    return tomllib.loads((REPO / "config" / "services.toml").read_text())["services"]["semantic-search"]["spawn"]


def test_the_semantic_search_spawn_runs_uss_through_the_wrapper() -> None:
    spawn = _semantic_search_spawn()
    want = (f"sh ${{POC_ROOT}}/mcp-gateway/scripts/uss_neo4j_env.sh ${{POC_ROOT}}/{ENV_FILE_REL} -- "
            "./target/release/uss-server")
    assert want in spawn, spawn


def test_the_python_consumer_expands_the_wrapper_paths(monkeypatch) -> None:
    monkeypatch.setenv("POC_ROOT", "/scratch-root")
    sys.path.insert(0, str(REPO))
    import importlib
    import src.config.health_config as hc
    hc = importlib.reload(hc)
    cmd = hc.SERVICE_STARTUP_COMMANDS["semantic-search"]
    assert "sh /scratch-root/mcp-gateway/scripts/uss_neo4j_env.sh /scratch-root/" + ENV_FILE_REL in cmd, cmd


def test_the_env_file_is_gitignored_and_only_an_empty_example_is_tracked() -> None:
    ignored = subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", "config/uss-neo4j.env"]).returncode
    assert ignored == 0, "config/uss-neo4j.env must be gitignored"
    example = REPO / "config" / "uss-neo4j.env.example"
    assert example.is_file(), f"{example} missing"
    values = dict(l.split("=", 1) for l in example.read_text().splitlines() if "=" in l and not l.startswith("#"))
    assert set(values) == set(NAMES), values.keys()
    assert values["NEO4J_PASSWORD"].strip() == "", "the tracked example must not carry a password"
