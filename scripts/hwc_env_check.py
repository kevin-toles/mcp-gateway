"""HWC pre-spawn environment check (ETDI-1.0.3144, AC-ETDI-1.0.767).

Run by a native service's spawn line, with the service's own venv interpreter, before the
service starts. It compares the installed distributions with the project's declared
requirements, which are pyproject.toml [project].dependencies (what `pip install -e .`
installs). Each requirement whose marker applies must be installed at a version inside
its range.

  --mode refuse  drift: report on stderr, exit 78 (EX_CONFIG); the spawn stops.
  --mode flag    drift: report on stderr, exit 0; the spawn continues.

It reads metadata only. It never installs, downloads or opens a connection: fixing drift
needs the user's yes, so the report prints the command for the user to run.
"""

import argparse
import re
import sys
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

try:  # every venv with pip carries packaging; a project may also install it directly
    from pip._vendor.packaging.requirements import InvalidRequirement, Requirement
except ImportError:  # pragma: no cover - venv created without pip
    from packaging.requirements import InvalidRequirement, Requirement

EX_CONFIG = 78


def _normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def declared(project: Path) -> list[str]:
    data = tomllib.loads((project / "pyproject.toml").read_text())
    return list(data.get("project", {}).get("dependencies", []))


def drift(requirements: list[str]) -> list[str]:
    """One line per requirement this environment does not satisfy."""
    problems = []
    for line in requirements:
        try:
            req = Requirement(line)
        except InvalidRequirement as err:
            problems.append(f"{line!r}: unparsable requirement ({err})")
            continue
        if req.marker is not None and not req.marker.evaluate({"extra": ""}):
            continue
        try:
            installed = version(_normalise(req.name))
        except PackageNotFoundError:
            problems.append(f"{req.name}{req.specifier}: missing")
            continue
        if req.specifier and not req.specifier.contains(installed, prereleases=True):
            problems.append(f"{req.name}{req.specifier}: installed {installed} is out of range")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("refuse", "flag"), required=True)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    project = args.project.resolve()

    try:
        problems = drift(declared(project))
    except FileNotFoundError:
        problems = [f"{project / 'pyproject.toml'} not found: no declared requirements to check"]
    except tomllib.TOMLDecodeError as err:
        problems = [f"{project / 'pyproject.toml'} is unparsable: {err}"]
    if not problems:
        return 0

    verdict = "refusing the spawn" if args.mode == "refuse" else "flagged, spawn continues"
    print(f"HWC env check: {project} ({sys.executable}) drifts from its declared requirements, {verdict}:",
          file=sys.stderr)
    for problem in problems:
        print(f"  - {problem}", file=sys.stderr)
    print(f"  fix (needs the user's yes; HWC never installs): cd {project} && .venv/bin/pip install -e .",
          file=sys.stderr)
    return EX_CONFIG if args.mode == "refuse" else 0


if __name__ == "__main__":
    sys.exit(main())
