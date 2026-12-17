"""ETDI-1.0.3286 + .3291 INTEGRATION (ETDI v1.155/v1.156): the HWC struct-analyzer spawn turns on SAS's result cache
and its snapshot intake, on the DB-Infra build-caches volume, never the main disk.

- .3286: SAS's result cache was inert live, because the spawn set no root for it; SAS .3285 gives the cache its own
  setting, STRUCT_ANALYZER_RESULT_CACHE_ROOT (one absolute folder; SAS creates its subfolders on first use).
- .3291: the user's answer "Turn it on" (outbound fetches from code forges): STRUCT_ANALYZER_INTAKE_ROOT, a folder of
  its own (mirrors, blobs and materialised trees; with the result-cache root set the intake uses that cache), plus
  STRUCT_ANALYZER_INTAKE_FORGES, the allowed forge hosts. The two test-only settings
  (STRUCT_ANALYZER_INTAKE_EGRESS_EXCEPTIONS, STRUCT_ANALYZER_INTAKE_ALLOW_HTTP) stay unset live, and no credential is
  configured (a private repo's token comes per request).

Setting names and semantics are SAS's (local_34aba7e1, .3285 respecified, v1.155)."""
from __future__ import annotations

import shlex
import tomllib
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO / "config" / "services.toml"
BUILD_CACHES = PurePosixPath("/Volumes/TDS-Database-Infrastructure/build-caches")
CACHE_ROOT = str(BUILD_CACHES / "sas-result-cache")
INTAKE_ROOT = str(BUILD_CACHES / "sas-intake")
FORGES = "github.com"


def _sas_env() -> dict[str, str]:
    """`KEY=value` assignments in the struct-analyzer spawn as sh receives it from HWC (`sh -c '<spawn>'`, shlex
    split, as manifest.rs spawn_cmd + spawn.rs spawn_native_process do), up to `exec ./struct-analyzer`."""
    with open(MANIFEST_PATH, "rb") as f:
        spawn = tomllib.load(f)["services"]["struct-analyzer"]["spawn"]
    inner = shlex.split(f"sh -c '{spawn}'")[2]
    words = shlex.split(inner.split("exec ./struct-analyzer")[0].split("&&")[-1])
    return dict(w.split("=", 1) for w in words if "=" in w and w.split("=", 1)[0].isupper())


def test_the_result_cache_root_is_set_on_build_caches() -> None:
    assert _sas_env().get("STRUCT_ANALYZER_RESULT_CACHE_ROOT") == CACHE_ROOT, _sas_env()


def test_the_intake_root_is_its_own_folder_on_build_caches() -> None:
    env = _sas_env()
    assert env.get("STRUCT_ANALYZER_INTAKE_ROOT") == INTAKE_ROOT, env
    assert env["STRUCT_ANALYZER_INTAKE_ROOT"] != env.get("STRUCT_ANALYZER_RESULT_CACHE_ROOT")


def test_both_sas_data_roots_are_off_the_main_disk() -> None:
    env = _sas_env()
    for key in ("STRUCT_ANALYZER_RESULT_CACHE_ROOT", "STRUCT_ANALYZER_INTAKE_ROOT"):
        assert PurePosixPath(env.get(key, "/")).is_relative_to(BUILD_CACHES), (key, env.get(key))


def test_the_intake_forges_are_set() -> None:
    assert _sas_env().get("STRUCT_ANALYZER_INTAKE_FORGES") == FORGES, _sas_env()


def test_the_test_only_intake_settings_and_any_credential_stay_out_of_the_spawn() -> None:
    env = _sas_env()
    for key in ("STRUCT_ANALYZER_INTAKE_EGRESS_EXCEPTIONS", "STRUCT_ANALYZER_INTAKE_ALLOW_HTTP"):
        assert key not in env, f"{key} is test-only; it must stay unset live"
    assert not [k for k in env if any(w in k for w in ("TOKEN", "PASSWORD", "SECRET", "CREDENTIAL"))], sorted(env)


def test_the_existing_sas_settings_are_kept() -> None:
    env = _sas_env()
    assert env.get("STRUCT_ANALYZER_PORT") == ":8088"
    assert env.get("STRUCT_ANALYZER_ALLOWED_ROOTS") == "/Volumes/TDS-Primary-SSD/Code Reference Engine [CRE]:${POC_ROOT}"
