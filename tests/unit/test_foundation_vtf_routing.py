"""Theoretical-foundations books name the Foundation VTF on both COS legs (AC-ETDI-1.0.660, BEH-01.07).

Design §7 `VTF_FOUNDATION_PATH` (default `ai-platform-data/vtfs/foundations/ESC_validated_term_filter.json`, v0.653,
user 2026-12-08): "also the VTF every caller names for theoretical-foundations documents on both COS legs, extract
plus enrich, with no seed override (BEH-01.07); COS takes vtf_path from the request plus holds no corpus routing
(ADR-011 §5)". Other collections send no vtf_path (the COS default applies). A caller's explicit vtf_path wins.

ETDI-1.0.2676 (enrich) plus ETDI-1.0.2678 (extract). Black-box through each tool handler: the enrich tool's request
is read from the runner script it writes; the extract tool's from the payload it dispatches.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from src.security.output_sanitizer import OutputSanitizer
from src.tool_dispatcher import DispatchResult, ToolDispatcher

TF = "theoretical foundations collections"
SE = "software engineering collections"
AIS = "ai safety collections"
DEFAULT_REL = "ai-platform-data/vtfs/foundations/ESC_validated_term_filter.json"


@pytest.fixture
def poc_root(tmp_path, monkeypatch):
    root = tmp_path / "POC"
    root.mkdir()
    monkeypatch.setenv("POC_ROOT", str(root))
    monkeypatch.delenv("VTF_FOUNDATION_PATH", raising=False)
    return root


def _collection(root: Path, collection: str, leaf: str, name: str = "Book One.json") -> Path:
    d = root / "ai-platform-data" / collection / leaf
    d.mkdir(parents=True)
    (d / name).write_text('{"title": "t"}')
    return d


# ── enrich leg (ETDI-1.0.2676) ─────────────────────────────────────────


class _Health:
    status_code = 200


class _FakeClient:
    def __init__(self, *a, **k):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def get(self, url):
        return _Health()


@pytest.fixture
def enrich(monkeypatch):
    import src.tools.batch_enrich_metadata as m

    monkeypatch.setattr(m.httpx, "AsyncClient", _FakeClient)
    monkeypatch.setattr(m, "_co_enrich_url", lambda: "http://co.test/api/v1/workflows/enrich-book")
    monkeypatch.setattr(
        m.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="", stderr="")
    )
    handler = m.create_handler(AsyncMock(spec=ToolDispatcher), OutputSanitizer())
    scripts: list[str] = []

    async def run(**kw):
        out = await handler(**kw)
        scripts.append(out["script"])
        body = Path(out["script"]).read_text()
        get = lambda var: re.search(rf"^{var}='(.*)'$", body, re.M).group(1)  # noqa: E731
        return {"vtf": get("VTF_PATH"), "seeds": get("SEED_CONCEPTS_JSON")}

    yield run
    for s in scripts:
        Path(s).unlink(missing_ok=True)


@pytest.mark.asyncio
async def test_enrich_auto_mode_names_the_foundation_vtf_for_a_tf_collection(poc_root, enrich, tmp_path):
    meta = _collection(poc_root, TF, "ext_metadata", "Book One_metadata.json")
    got = await enrich(metadata_dir=str(meta), output_dir=str(tmp_path / "out"))
    assert got["vtf"] == str(poc_root / DEFAULT_REL)


@pytest.mark.asyncio
async def test_enrich_tf_payload_carries_no_seed_override(poc_root, enrich, tmp_path):
    meta = _collection(poc_root, TF, "ext_metadata", "Book One_metadata.json")
    seeds = poc_root / "ai-platform-data" / "data" / "foundation_seed_concepts.py"
    seeds.parent.mkdir(parents=True)
    seeds.write_text('SEED_SCIENTIFIC_CONCEPTS = ["stale anchor"]\n')
    got = await enrich(metadata_dir=str(meta), output_dir=str(tmp_path / "out"))
    assert got["seeds"] == ""


@pytest.mark.asyncio
async def test_enrich_reads_a_relative_vtf_foundation_path_under_the_poc_root(poc_root, enrich, tmp_path, monkeypatch):
    monkeypatch.setenv("VTF_FOUNDATION_PATH", "ai-platform-data/vtfs/foundations/other.json")
    meta = _collection(poc_root, TF, "ext_metadata", "Book One_metadata.json")
    got = await enrich(metadata_dir=str(meta), output_dir=str(tmp_path / "out"))
    assert got["vtf"] == str(poc_root / "ai-platform-data/vtfs/foundations/other.json")


@pytest.mark.asyncio
async def test_enrich_uses_an_absolute_vtf_foundation_path_as_given(poc_root, enrich, tmp_path, monkeypatch):
    monkeypatch.setenv("VTF_FOUNDATION_PATH", "/elsewhere/foundation.json")
    meta = _collection(poc_root, TF, "ext_metadata", "Book One_metadata.json")
    got = await enrich(metadata_dir=str(meta), output_dir=str(tmp_path / "out"))
    assert got["vtf"] == "/elsewhere/foundation.json"


@pytest.mark.asyncio
@pytest.mark.parametrize("collection", [SE, AIS])
async def test_enrich_auto_mode_names_no_vtf_for_other_collections(poc_root, enrich, tmp_path, collection):
    meta = _collection(poc_root, collection, "ext_metadata", "Book One_metadata.json")
    got = await enrich(metadata_dir=str(meta), output_dir=str(tmp_path / "out"))
    assert got["vtf"] == ""


@pytest.mark.asyncio
async def test_enrich_explicit_vtf_path_wins(poc_root, enrich, tmp_path):
    meta = _collection(poc_root, TF, "ext_metadata", "Book One_metadata.json")
    got = await enrich(metadata_dir=str(meta), output_dir=str(tmp_path / "out"), vtf_path="/caller/vtf.json")
    assert got["vtf"] == "/caller/vtf.json"


# ── extract leg (ETDI-1.0.2678) ────────────────────────────────────────


def _ok() -> DispatchResult:
    return DispatchResult(status_code=200, body={"total_chapters": 1}, headers={}, elapsed_ms=1.0)


async def _extract_options(input_dir: Path, tmp_path: Path, **kw) -> list[dict]:
    from src.tools.batch_extract_metadata import create_handler

    d = AsyncMock(spec=ToolDispatcher)
    d.dispatch = AsyncMock(return_value=_ok())
    await create_handler(d, OutputSanitizer())(input_dir=str(input_dir), output_dir=str(tmp_path / "meta"), **kw)
    assert d.dispatch.call_count == 1
    return [c[0][1]["options"] for c in d.dispatch.call_args_list]


@pytest.mark.asyncio
async def test_extract_forwards_the_callers_vtf_path_unchanged(poc_root, tmp_path, monkeypatch):
    monkeypatch.setattr("src.tools.batch_extract_metadata.PROGRESS_LOG", str(tmp_path / "p.log"))
    raw = _collection(poc_root, SE, "raw")
    (opts,) = await _extract_options(raw, tmp_path, vtf_path="/caller/vtf.json")
    assert opts.get("vtf_path") == "/caller/vtf.json"


@pytest.mark.asyncio
async def test_extract_names_the_foundation_vtf_for_a_tf_collection(poc_root, tmp_path, monkeypatch):
    monkeypatch.setattr("src.tools.batch_extract_metadata.PROGRESS_LOG", str(tmp_path / "p.log"))
    raw = _collection(poc_root, TF, "ext_raw")
    (opts,) = await _extract_options(raw, tmp_path)
    assert opts.get("vtf_path") == str(poc_root / DEFAULT_REL)


@pytest.mark.asyncio
@pytest.mark.parametrize("collection", [SE, AIS])
async def test_extract_names_no_vtf_for_other_collections(poc_root, tmp_path, monkeypatch, collection):
    monkeypatch.setattr("src.tools.batch_extract_metadata.PROGRESS_LOG", str(tmp_path / "p.log"))
    raw = _collection(poc_root, collection, "ext_raw")
    (opts,) = await _extract_options(raw, tmp_path)
    assert "vtf_path" not in opts
    assert opts == {"enable_summary": False}
