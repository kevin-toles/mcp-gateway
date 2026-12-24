"""mcp-gateway's batch_extract_standalone.py dispatches the per-book label-confirm job (ETDI .2779 REFACTOR, AC-ETDI-1.0.469).

§9 OQ#110 COS Q4 (i) (v0.659): the direct extract-book callers move to the job. After .2776 extract-book makes no SAS
call, so a caller that stops at extract-book leaves every block's tag state unset. Like COS's two scripts (48d3b8e),
this script posts `/api/v1/workflows/confirm-labels {"metadata_path": <the book's metadata file>}` once per book after
that book's extract-book call succeeds, logs the book's status, and does not retry (an unconfirmed book is in COS's
admin queue, GET /api/v1/workflows/confirm-labels/queue). A book whose extract fails gets no confirm call, and a failed
confirm does not turn the book into a failed extract.

The script also globbed os.path.join(input_dir, pattern) unescaped, the AC-.688 bug class COS fixed in its own two
scripts: a '[CLEANED]' input dir listed no books. The input dir is escaped; --file-pattern stays a glob.
No network: httpx.Client is a MockTransport client answering in COS's JSON shapes; the health check is stubbed.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "batch_extract_standalone.py"
BOOKS = ("Why Reactive?", "Plain Book")


def _load():
    spec = importlib.util.spec_from_file_location("batch_extract_standalone_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _transport(calls: list[tuple[str, dict]], fail_extract_for: str = "", fail_confirm: bool = False):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append((request.url.path, body))
        if request.url.path.endswith("/confirm-labels"):
            if fail_confirm:
                return httpx.Response(503, json={"detail": "sas down"})
            return httpx.Response(200, json={"metadata_path": body["metadata_path"], "status": "confirmed", "blocks": 2})
        if fail_extract_for and fail_extract_for in body["input_path"]:
            return httpx.Response(500, json={"detail": "boom"})
        return httpx.Response(200, json={"total_chapters": 1, "unique_keywords": 3, "unique_concepts": 2,
                                         "total_code_blocks": 0})
    return httpx.MockTransport(handler)


def _books(tmp_path: Path) -> tuple[Path, Path]:
    raw = tmp_path / "[CLEANED]" / "raw"
    raw.mkdir(parents=True)
    for name in BOOKS:
        (raw / f"{name}.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "metadata"
    out.mkdir()
    return raw, out


def _run(tmp_path, monkeypatch, **transport_kw) -> tuple[list[tuple[str, dict]], Path, int]:
    raw, out = _books(tmp_path)
    module = _load()
    calls: list[tuple[str, dict]] = []
    real = httpx.Client
    transport = _transport(calls, **transport_kw)
    monkeypatch.setattr(module.httpx, "Client", lambda *a, **kw: real(transport=transport))
    monkeypatch.setattr(module, "_health_check", lambda url: None)
    monkeypatch.setattr(sys, "argv", ["batch_extract_standalone.py", "--input-dir", str(raw), "--output-dir", str(out),
                                      "--co-url", "http://cos"])
    code = 0
    try:
        module.main()
    except SystemExit as e:
        code = e.code or 0
    return calls, out, code


def _confirms(calls) -> list[str]:
    return [b["metadata_path"] for p, b in calls if p.endswith("/confirm-labels")]


def test_a_cleaned_input_dir_lists_its_books(tmp_path, monkeypatch) -> None:
    calls, _, _ = _run(tmp_path, monkeypatch)
    extracted = sorted(Path(b["input_path"]).stem for p, b in calls if p.endswith("/extract-book"))
    assert extracted == sorted(BOOKS)


def test_each_extracted_book_gets_one_confirm_labels_call_after_its_extract(tmp_path, monkeypatch) -> None:
    calls, out, code = _run(tmp_path, monkeypatch)
    assert sorted(_confirms(calls)) == sorted(str(out / f"{s}_metadata.json") for s in BOOKS)
    kinds = ["confirm" if p.endswith("/confirm-labels") else "extract" for p, _ in calls]
    assert kinds == ["extract", "confirm", "extract", "confirm"]   # each book: extract, then its confirm
    assert code == 0


def test_a_book_whose_extract_fails_gets_no_confirm_call(tmp_path, monkeypatch) -> None:
    calls, out, _ = _run(tmp_path, monkeypatch, fail_extract_for="Plain Book")
    assert _confirms(calls) == [str(out / "Why Reactive?_metadata.json")]


def test_a_failed_confirm_is_not_retried_and_does_not_fail_the_book(tmp_path, monkeypatch) -> None:
    calls, _, code = _run(tmp_path, monkeypatch, fail_confirm=True)
    assert len(_confirms(calls)) == len(BOOKS)   # one call per book, no retry
    assert code == 0                             # both extracts succeeded
