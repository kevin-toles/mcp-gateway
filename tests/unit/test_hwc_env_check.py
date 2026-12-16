"""ETDI-1.0.3143 (AC-ETDI-1.0.767): HWC's pre-spawn environment check.

scripts/hwc_env_check.py compares the running interpreter's installed distributions with
the project's declared requirements (pyproject [project].dependencies, which is what
`pip install -e .` installs). It reports each missing or out-of-range package by name.
Refuse mode exits 78 (EX_CONFIG). Flag mode exits 0 with the same report. It never
installs or downloads anything.

These tests run the script with this interpreter against scratch projects in tmp_path;
no venv or service is touched.
"""

import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "hwc_env_check.py"
ABSENT = "hwc-scratch-absent-pkg"


def _project(tmp_path: Path, deps: list[str]) -> Path:
    body = ", ".join(json.dumps(d) for d in deps)  # TOML basic strings take JSON escapes
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\nname = "scratch"\nversion = "0"\ndependencies = [{body}]\n'
    )
    return tmp_path


def _run(project: Path, mode: str = "refuse") -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--mode", mode, "--project", str(project)],
        capture_output=True, text=True, timeout=60,
    )


def test_refuses_a_missing_package_and_names_it(tmp_path):
    out = _run(_project(tmp_path, [ABSENT, "pip>=1"]))
    assert out.returncode == 78, out
    assert ABSENT in out.stderr
    assert "missing" in out.stderr


def test_names_every_drifted_package_not_only_the_first(tmp_path):
    out = _run(_project(tmp_path, [ABSENT, "hwc-scratch-second-absent", "pip<1"]))
    assert out.returncode == 78, out
    for name in (ABSENT, "hwc-scratch-second-absent", "pip"):
        assert name in out.stderr, (name, out.stderr)


def test_refuses_an_out_of_range_package_with_installed_version_and_range(tmp_path):
    out = _run(_project(tmp_path, ["pip<1"]))
    assert out.returncode == 78, out
    assert "pip" in out.stderr and "<1" in out.stderr and version("pip") in out.stderr


def test_passes_a_satisfied_environment(tmp_path):
    out = _run(_project(tmp_path, ["pip>=1", "PIP[unknown-extra]>=1"]))
    assert out.returncode == 0, out


def test_matches_names_after_normalisation(tmp_path):
    # PEP 503: Pip, pip and "p_i_p"-style spellings name one distribution.
    out = _run(_project(tmp_path, ["Pip>=1"]))
    assert out.returncode == 0, out


def test_skips_a_requirement_whose_marker_does_not_apply(tmp_path):
    out = _run(_project(tmp_path, [f'{ABSENT}; sys_platform == "win32"', "pip>=1"]))
    assert out.returncode == 0, out


def test_flag_mode_reports_the_drift_and_lets_the_spawn_continue(tmp_path):
    out = _run(_project(tmp_path, [ABSENT]), mode="flag")
    assert out.returncode == 0, out
    assert ABSENT in out.stderr


def test_a_project_without_declared_requirements_passes(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "scratch"\nversion = "0"\n')
    out = _run(tmp_path)
    assert out.returncode == 0, out


def test_a_missing_pyproject_is_refused_with_the_reason(tmp_path):
    out = _run(tmp_path)
    assert out.returncode == 78, out
    assert "pyproject.toml" in out.stderr


def test_the_check_never_runs_pip_or_opens_a_socket():
    source = SCRIPT.read_text()
    for forbidden in ("subprocess", "socket", "urllib", "http.client", "os.system", "ensurepip", "pip._internal"):
        assert forbidden not in source, forbidden


VENV_SERVICES = ("ai-agents", "code-orchestrator", "audit-service", "context-management-service",
                 "llm-gateway", "mcp-gateway")


def test_python_spawn_consumer_fills_env_drift_from_the_manifest():
    # The Python side (SERVICE_STARTUP_COMMANDS, restart commands) runs the same spawn lines as the
    # Rust daemon, so it must expand ${ENV_DRIFT} the same way: the field, default "refuse" (v0.909).
    from src.config import health_config as hc

    for key in VENV_SERVICES:
        command = hc.SERVICE_STARTUP_COMMANDS[key]
        assert "${ENV_DRIFT}" not in command, (key, command)
        assert "hwc_env_check.sh refuse" in command, (key, command)
        assert "pip install" not in command, (key, command)
