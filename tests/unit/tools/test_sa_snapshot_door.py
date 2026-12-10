"""ETDI-1.0.2908 RED (AC-ETDI-1.0.703, design §5.2.3a, §9 OQ#115 (c)).

The Admin MCP door accepts a hosted-intake snapshot next to its existing path
arguments (two-door rule, v0.679): a snapshot goes to struct-analyzer unchanged
under ``source_snapshot`` (v0.682 rename: ``snapshot`` already means an architecture snapshot on
sa_evaluate_fitness plus sa_detect_drift) with no path field; a request carrying both a snapshot and a
path is refused without calling struct-analyzer; a path-only request is sent as
today. Shapes are the ones agreed with SAS for .2898/.2899 (url, commit,
base_tree, overlay upsert/delete/rename; or fingerprint). No live port: every
call goes to an httpx MockTransport.
"""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import ValidationError

from src.core.config import Settings
from src.security.output_sanitizer import OutputSanitizer
from src.tool_dispatcher import ToolDispatcher

OVERLAY_SNAPSHOT = {
    "url": "https://example.com/acme/app.git",
    "commit": "a" * 40,
    "base_tree": "b" * 40,
    "overlay": {
        "upsert": [{"path": "pkg/x.go", "sha256": "c" * 64, "mode": "100644", "content": "cGFja2FnZSB4Cg=="}],
        "delete": ["pkg/old.go"],
        "rename": [{"from": "pkg/a.go", "to": "pkg/b.go"}],
    },
}
FINGERPRINT_SNAPSHOT = {"fingerprint": "d" * 64}

# tool module, path kwargs for a path-only call, path field names on the wire
TOOLS = [
    ("sa_detect_patterns", {"source_path": "/repo"}, ("source_path",)),
    ("sa_detect_boundaries", {"source_path": "/repo"}, ("source_path",)),
    ("sa_detect_events", {"source_path": "/repo"}, ("source_path",)),
    ("sa_detect_messaging", {"source_path": "/repo"}, ("source_path",)),
    ("sa_detect_dead_code", {"source_path": "/repo"}, ("source_path",)),
    ("sa_build_call_graph", {"source_paths": ["/repo"]}, ("source_paths",)),
    ("sa_extract_architecture", {"source_path": "/repo"}, ("source_path",)),
    ("sa_architecture_mapping_log", {"source_path": "/repo"}, ("source_path", "source_paths")),
]


def _handler(tool: str, calls: list):
    def record(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content) if request.content else {})
        return httpx.Response(200, json={"ok": True})

    dispatcher = ToolDispatcher(Settings())
    dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(record))
    module = __import__(f"src.tools.{tool}", fromlist=["create_handler"])
    return module.create_handler(dispatcher, OutputSanitizer())


@pytest.mark.asyncio
@pytest.mark.parametrize("tool,path_kwargs,path_fields", TOOLS)
@pytest.mark.parametrize("snapshot", [OVERLAY_SNAPSHOT, FINGERPRINT_SNAPSHOT])
async def test_snapshot_is_passed_through_unchanged_with_no_path_field(tool, path_kwargs, path_fields, snapshot):
    calls: list = []
    handler = _handler(tool, calls)

    await handler(source_snapshot=snapshot)

    assert len(calls) == 1
    assert calls[0]["source_snapshot"] == snapshot
    for field in path_fields:
        assert field not in calls[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("tool,path_kwargs,path_fields", TOOLS)
async def test_snapshot_plus_path_is_refused_without_calling_sas(tool, path_kwargs, path_fields):
    calls: list = []
    handler = _handler(tool, calls)

    with pytest.raises(ValueError, match="source_snapshot"):
        await handler(source_snapshot=OVERLAY_SNAPSHOT, **path_kwargs)

    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("tool,path_kwargs,path_fields", TOOLS)
async def test_path_only_request_is_sent_as_today(tool, path_kwargs, path_fields):
    calls: list = []
    handler = _handler(tool, calls)

    await handler(**path_kwargs)

    assert len(calls) == 1
    assert "source_snapshot" not in calls[0]
    for key, value in path_kwargs.items():
        assert calls[0][key] == value


SCHEMAS = [
    ("SAAnalysisInput", {"source_path": "/repo"}),
    ("SADeadCodeInput", {"source_path": "/repo"}),
    ("SACallGraphInput", {"source_paths": ["/repo"]}),
    ("SAExtractArchitectureInput", {"source_path": "/repo"}),
    ("SAMappingLogInput", {"source_path": "/repo"}),
]


@pytest.mark.parametrize("name,path_kwargs", SCHEMAS)
def test_input_schema_accepts_a_snapshot_alone(name, path_kwargs):
    from src.models import schemas

    model = getattr(schemas, name)(source_snapshot=OVERLAY_SNAPSHOT)
    assert model.source_snapshot == OVERLAY_SNAPSHOT


@pytest.mark.parametrize("name,path_kwargs", SCHEMAS)
def test_input_schema_refuses_snapshot_plus_path(name, path_kwargs):
    from src.models import schemas

    with pytest.raises(ValidationError, match="source_snapshot"):
        getattr(schemas, name)(source_snapshot=OVERLAY_SNAPSHOT, **path_kwargs)


@pytest.mark.parametrize("name,path_kwargs", SCHEMAS)
def test_input_schema_still_accepts_a_path_alone(name, path_kwargs):
    from src.models import schemas

    model = getattr(schemas, name)(**path_kwargs)
    assert model.source_snapshot is None
