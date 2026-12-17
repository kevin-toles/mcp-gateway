"""ETDI-1.0.3276 RED (AC-ETDI-1.0.486; OQ#153 "Stable signing identity (Recommended)", the user via the orchestrator,
ETDI v1.133): the shim is built signed with one configured code-signing identity, so macOS TCC keeps its grants
(removable-volume access) across rebuilds.

The live shim is ad-hoc, linker-signed: its designated requirement is a bare cdhash, so every rebuild is a new app to
TCC and the user's Allow is lost. scripts/build_shim_signed.sh must:
- take the identity name from the SHIM_SIGNING_IDENTITY setting, defaulting to "POC Shim Code Signing" (a
  certificate's common name, not a credential); an overridden name is the one searched for and signed with;
- refuse to build when that identity is not a valid code-signing identity (no ad-hoc fallback, never an unsigned
  shim);
- build, sign the release binary with that identity and a fixed identifier, and verify it;
- fail unless the designated requirement is that identifier plus a certificate hash, not a cdhash;
- (real signing, skipped until the user's identity exists) give two different binaries the same designated
  requirement.

Stubs stand in for `security`, `cargo` and `codesign` on PATH in the first four: no keychain is read, nothing is
built or signed. The real-signing test only signs copies of /usr/bin/true and /usr/bin/false in a temp folder."""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_shim_signed.sh"
DEFAULT = "POC Shim Code Signing"
NAME = "Fake Test Signing Identity"           # an override
IDENT = "com.kevintoles.shim-mcp-gateway"
GOOD_DR = f'designated => identifier "{IDENT}" and certificate root = H"0123456789abcdef0123456789abcdef01234567"'
CDHASH_DR = 'designated => cdhash H"886c3af7857e0771fbd924d1f846da38a6e8bbe2"'
def _listing(name: str) -> str:
    return f'  1) 0123456789ABCDEF0123456789ABCDEF01234567 "{name}"\n     1 valid identities found'


PRESENT = _listing(NAME)
ABSENT = "     0 valid identities found"


def _stub(bin_dir: Path, name: str, body: str) -> None:
    p = bin_dir / name
    p.write_text("#!/bin/sh\n" + body)
    p.chmod(p.stat().st_mode | stat.S_IXUSR)


def _run(tmp_path: Path, identities: str, dr: str, name: str | None = NAME):
    assert SCRIPT.is_file(), f"{SCRIPT} does not exist"
    bins, calls, target = tmp_path / "bin", tmp_path / "calls.log", tmp_path / "target"
    bins.mkdir()
    log = f'echo "$(basename "$0") $*" >> "{calls}"\n'
    _stub(bins, "security", log + f"cat <<'EOF'\n{identities}\nEOF\n")
    _stub(bins, "cargo", log + f'mkdir -p "{target}/release" && : > "{target}/release/shim-mcp-gateway"\n')
    _stub(bins, "codesign", log + f'case "$*" in *-r-*) echo \'{dr}\' >&2 ;; esac\nexit 0\n')
    env = {**os.environ, "PATH": f"{bins}:/usr/bin:/bin", "CARGO_TARGET_DIR": str(target)}
    env.pop("SHIM_SIGNING_IDENTITY", None)
    if name is not None:
        env["SHIM_SIGNING_IDENTITY"] = name
    out = subprocess.run(["/bin/sh", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60)
    return out, (calls.read_text().splitlines() if calls.exists() else [])


def test_unset_the_default_identity_is_searched_for_and_signed_with(tmp_path: Path) -> None:
    out, calls = _run(tmp_path, _listing(DEFAULT), GOOD_DR, name=None)
    assert out.returncode == 0, out.stderr[-400:]
    assert any(c.startswith("codesign ") and f"--sign {DEFAULT} --identifier" in c for c in calls), calls


def test_an_overridden_name_is_the_one_searched_for_and_signed_with(tmp_path: Path) -> None:
    out, calls = _run(tmp_path, _listing(DEFAULT), GOOD_DR)       # only the default exists: the override is missing
    assert out.returncode == 3 and NAME in out.stderr, "the override was not the name searched for"
    assert not [c for c in calls if c.startswith(("cargo", "codesign"))], f"built or signed anyway: {calls}"
    second = tmp_path / "with-override"
    second.mkdir()
    out, calls = _run(second, PRESENT, GOOD_DR)                    # the override exists
    assert out.returncode == 0, out.stderr[-400:]
    assert any(c.startswith("codesign ") and f"--sign {NAME} --identifier" in c for c in calls), calls


def test_without_the_identity_it_refuses_before_building(tmp_path: Path) -> None:
    out, calls = _run(tmp_path, ABSENT, GOOD_DR)
    assert out.returncode == 3, "built without the signing identity (exit 3 expected)"
    assert NAME in out.stderr, "the refusal must name the identity"
    assert not [c for c in calls if c.startswith(("cargo", "codesign"))], f"built or signed anyway: {calls}"


def test_with_the_identity_it_builds_signs_by_name_and_verifies(tmp_path: Path) -> None:
    out, calls = _run(tmp_path, PRESENT, GOOD_DR)
    assert out.returncode == 0, out.stderr[-400:]
    binary = str(tmp_path / "target" / "release" / "shim-mcp-gateway")
    cargo = [c for c in calls if c.startswith("cargo ")]
    assert cargo and all(f in cargo[0].split() for f in ("build", "--release", "--offline")), calls
    assert "shim-mcp-gateway" in cargo[0], calls
    sign = [c for c in calls if c.startswith("codesign ") and "--sign" in c]
    assert sign == [f"codesign --force --sign {NAME} --identifier {IDENT} {binary}"], calls
    order = [i for i, c in enumerate(calls) if c.startswith(("cargo ", "codesign "))]
    assert calls[order[0]].startswith("cargo "), "signing must follow the build"
    assert any(c.startswith("codesign --verify") for c in calls), "the signature is not verified"


@pytest.mark.parametrize("dr", [CDHASH_DR, 'designated => identifier "something-else" and certificate root = H"00"'])
def test_a_designated_requirement_that_is_not_the_identifier_plus_a_certificate_fails(tmp_path: Path, dr: str) -> None:
    out, _ = _run(tmp_path, PRESENT, dr)
    assert out.returncode == 4, f"accepted designated requirement (exit 4 expected): {dr}"


def _real_identity() -> str | None:
    name = os.environ.get("SHIM_SIGNING_IDENTITY") or DEFAULT
    if not shutil.which("security"):
        return None
    listed = subprocess.run(["security", "find-identity", "-v", "-p", "codesigning"], capture_output=True, text=True)
    return name if f'"{name}"' in listed.stdout else None


@pytest.mark.skipif(_real_identity() is None, reason="the signing identity is not a valid identity yet (user step)")
def test_two_different_binaries_get_the_same_designated_requirement(tmp_path: Path) -> None:
    drs = []
    for src in ("/usr/bin/true", "/usr/bin/false"):
        dst = tmp_path / Path(src).name
        shutil.copy(src, dst)
        out = subprocess.run(["/bin/sh", str(SCRIPT), "sign", str(dst)], capture_output=True, text=True, timeout=120)
        assert out.returncode == 0, out.stderr[-400:]
        dr = subprocess.run(["codesign", "-d", "-r-", str(dst)], capture_output=True, text=True).stderr
        drs.append([line for line in (dr + out.stdout).splitlines() if line.startswith("designated =>")][0])
    assert drs[0] == drs[1], drs
    assert "cdhash" not in drs[0] and "certificate" in drs[0] and f'identifier "{IDENT}"' in drs[0], drs[0]
