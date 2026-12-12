"""COS's required settings reach COS in both runtime modes (ETDI-1.0 §7; dual-runtime rule).

§7 marks these COS service settings "none — required" (no code default):
- `CODE_LINE_MODEL_DIR`: "Directory of the verified code-detection bundle (BEH-01.12 step 6)". COS refuses every
  extract-book without it (`code_block_detector.py`: "CODE_LINE_MODEL_DIR is required … and is not set").
- `CHAPTER_MAX_SHARE`, `CHAPTER_CHECK_MIN_PAGES`: "set from the ETDI-1.0.920 answer-key run" (COS
  `ChapterBoundaryCheck.from_settings`, read by `pdf_converter.py`).
(`CHAPTER_REPAIR_BACKUP_DIR` is required too, but only `scripts/repair_chapter_boundaries.py` reads it, not the service.)

Each must be set in both:
- native: the code-orchestrator spawn in config/services.toml (HWC), before uvicorn;
- docker: the code-orchestrator service of docker-compose.platform.yml at the POC root (a symlink to
  ai-platform-data/docker/docker-compose.platform.yml), read through POC_ROOT as test_dev_env_files.py does.

Found 2026-11-30 (OQ#110 (b) step 6): neither mode set CODE_LINE_MODEL_DIR, so all 278 extract-book calls to the
HWC-spawned COS returned 500. The two chapter settings were strict xfail until the user ruled 0.60 plus 100 on 2026-12-08 (.920 key run).
"""

from __future__ import annotations

import os
import shlex
import tomllib
from pathlib import Path, PurePosixPath

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
POC_ROOT = Path(os.environ.get("POC_ROOT", REPO.parent))
MANIFEST_PATH = REPO / "config" / "services.toml"
COMPOSE_PATH = POC_ROOT / "docker-compose.platform.yml"

# CHAPTER_MAX_SHARE = 0.60, CHAPTER_CHECK_MIN_PAGES = 100 from the .920 key run (user 2026-12-08, AC-ETDI-1.0.663).
REQUIRED = ["CODE_LINE_MODEL_DIR", "CHAPTER_MAX_SHARE", "CHAPTER_CHECK_MIN_PAGES"]
CHAPTER_VALUES = {"CHAPTER_MAX_SHARE": "0.60", "CHAPTER_CHECK_MIN_PAGES": "100"}


def _hwc_argv(spawn: str) -> list[str]:
    """What the HWC shim executes: `manifest.rs` `spawn_cmd()` wraps the spawn as `sh -c '<spawn>'` and
    `spawn.rs` `spawn_native_process` runs `shlex::split` of that (no shell in between)."""
    return shlex.split(f"sh -c '{spawn}'")


def _native_env() -> dict[str, str]:
    """`KEY=value` assignments in the code-orchestrator spawn as sh receives it from HWC, up to uvicorn."""
    with open(MANIFEST_PATH, "rb") as f:
        spawn = tomllib.load(f)["services"]["code-orchestrator"]["spawn"]
    words = shlex.split(_hwc_argv(spawn)[2].split(".venv/bin/uvicorn")[0].split("&&")[-1])
    return dict(w.split("=", 1) for w in words if "=" in w and w.split("=", 1)[0].isupper())


def _docker_service() -> dict:
    if not COMPOSE_PATH.exists():
        pytest.skip(f"{COMPOSE_PATH} not present")
    return yaml.safe_load(COMPOSE_PATH.read_text())["services"]["code-orchestrator"]


def _docker_env() -> dict[str, str]:
    env = _docker_service().get("environment") or []
    return dict(e.split("=", 1) for e in env) if isinstance(env, list) else {k: str(v) for k, v in env.items()}


@pytest.mark.parametrize("key", REQUIRED)
def test_the_native_spawn_sets_each_required_cos_setting(key: str) -> None:
    assert _native_env().get(key), f"services.toml code-orchestrator spawn does not set {key}"


@pytest.mark.parametrize("key", sorted(CHAPTER_VALUES))
def test_the_native_spawn_sets_the_ruled_chapter_check_values(key: str) -> None:
    assert _native_env().get(key) == CHAPTER_VALUES[key], (key, _native_env().get(key))


@pytest.mark.parametrize("key", REQUIRED)
def test_the_docker_service_sets_each_required_cos_setting(key: str) -> None:
    assert _docker_env().get(key), f"docker-compose.platform.yml code-orchestrator does not set {key}"


@pytest.mark.parametrize("key", sorted(CHAPTER_VALUES))
def test_the_docker_service_sets_the_ruled_chapter_check_values(key: str) -> None:
    assert _docker_env().get(key) == CHAPTER_VALUES[key], (key, _docker_env().get(key))


def test_docker_reads_the_same_bundle_as_native_through_a_read_only_bind() -> None:
    """The container's CODE_LINE_MODEL_DIR is the target of a read-only bind of the native bundle directory."""
    native = _native_env().get("CODE_LINE_MODEL_DIR")
    inside = _docker_env().get("CODE_LINE_MODEL_DIR")
    assert native and inside, (native, inside)
    binds = [v for v in _docker_service().get("volumes") or [] if isinstance(v, dict) and v.get("type") == "bind"]
    match = [v for v in binds if PurePosixPath(v["target"]) == PurePosixPath(inside)]
    assert match, f"no bind mount targets {inside}: {binds}"
    assert match[0]["source"] == native, (match[0]["source"], native)
    assert match[0].get("read_only") is True, match[0]


def test_hwc_hands_the_whole_cos_spawn_to_sh() -> None:
    """HWC's `sh -c '<spawn>'` + shlex split must give sh the spawn unchanged (argv = sh, -c, spawn).

    Found 2026-11-30: 2085756 single-quoted the bundle path inside the spawn. The quote closed HWC's wrapper, sh got
    a command ending in a bare `CODE_LINE_MODEL_DIR=/Volumes/…/Platform` assignment, exited 0 at once, and the
    restarted shim reported spawn_failed ExitedEarly(0) with no uvicorn started."""
    with open(MANIFEST_PATH, "rb") as f:
        spawn = tomllib.load(f)["services"]["code-orchestrator"]["spawn"]
    assert _hwc_argv(spawn) == ["sh", "-c", spawn]


# ---- OQ#59 switch (user decision 2026-12-12, "Switch to xfit (Recommended)"; ETDI v0.882 AC-.765 .3126) ----
# Both modes name the retrained bundle; run 202's bundle stays on disk, untouched, for the revert.
ANSWER_KEY_DIR = "/Volumes/TDS-Database-Infrastructure/Platform Data Sets [CLEANED]/evaluation/cos-code-line-answer-key"
XFIT_BUNDLE = f"{ANSWER_KEY_DIR}/bundle_oq59_xfit_2026-12-09"
RUN202_BUNDLE = f"{ANSWER_KEY_DIR}/bundle_option6_s202_2026-11-19"


def test_the_native_spawn_names_the_oq59_xfit_bundle() -> None:
    assert _native_env().get("CODE_LINE_MODEL_DIR") == XFIT_BUNDLE, _native_env().get("CODE_LINE_MODEL_DIR")


def test_the_docker_bind_names_the_oq59_xfit_bundle() -> None:
    inside = _docker_env().get("CODE_LINE_MODEL_DIR")
    binds = [v for v in _docker_service().get("volumes") or [] if isinstance(v, dict) and v.get("type") == "bind"]
    src = [v["source"] for v in binds if PurePosixPath(v["target"]) == PurePosixPath(inside)]
    assert src == [XFIT_BUNDLE], src


def test_run202_bundle_is_kept_for_the_revert() -> None:
    if not Path(ANSWER_KEY_DIR).is_dir():
        pytest.skip("DB-Infra volume not mounted")
    assert (Path(RUN202_BUNDLE) / "manifest.json").is_file(), RUN202_BUNDLE
