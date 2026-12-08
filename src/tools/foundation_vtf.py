"""Foundation VTF routing for theoretical-foundations collections (ETDI-1.0 §7 VTF_FOUNDATION_PATH, BEH-01.07).

Every caller names the Foundation VTF for theoretical-foundations documents on both COS legs, extract plus enrich,
with no seed override; other collections name none (the COS default applies). COS holds no corpus routing
(ADR-011 §5), so the routing lives with the caller.
"""

from __future__ import annotations

import os
from pathlib import Path

TF_COLLECTION_DIR = "theoretical foundations collections"
DEFAULT_VTF_FOUNDATION_PATH = "ai-platform-data/vtfs/foundations/ESC_validated_term_filter.json"


def poc_root() -> Path:
    """POC_ROOT when set (as HWC sets it), else the folder that holds this mcp-gateway checkout."""
    env = os.environ.get("POC_ROOT")
    return Path(env) if env else Path(__file__).resolve().parents[3]


def foundation_vtf_path() -> str:
    """VTF_FOUNDATION_PATH; a relative value resolves under the POC root."""
    value = os.environ.get("VTF_FOUNDATION_PATH") or DEFAULT_VTF_FOUNDATION_PATH
    p = Path(value).expanduser()
    return str(p if p.is_absolute() else poc_root() / p)


def is_theoretical_foundations(path: str) -> bool:
    return TF_COLLECTION_DIR in Path(path).parts
