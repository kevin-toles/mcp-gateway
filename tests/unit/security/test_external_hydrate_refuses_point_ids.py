"""ETDI-1.0.1742/.1743 (AC-ETDI-1.0.436), BEH-11.11 step 8 (v0.257): "an external hydrate or traverse accepts only
gateway-issued ids, never a computable point id (… hydrate resolves `af03ca38-…`, the uuid5 of "Building Web APIs with
ASP.NET Core:ch38" …)". Interim (orchestrator 2026-11-29, A3 (ii)): hydrate only; gateway-issued ids wait on the
opaque-id table.

USS-RS point ids are uuid5(NAMESPACE_URL, "ch-" + tier key) (ETDI BEH-08.02 step 2), so anyone who can guess a key can
compute its id and hydrate content they were never shown. The opaque-id table (§9 OQ#96 (b)) does not exist yet, so the
gateway — the external path — refuses every raw point id: bare, or written `{collection}_{point id}` (the two forms
unified-search-rs `/v1/hydrate` resolves, uss-server/src/routes/hydrate.rs `plan_lookups`). Qdrant point ids are UUIDs or
unsigned integers. Internal callers reach USS-RS directly and keep raw ids. The refusal is the coarse `not_found` (the
AC's test: "an external hydrate with the uuid5 of Building Web APIs with ASP.NET Core:ch38 gets not_found"); what was
refused goes to the audit log, and nothing reaches USS-RS.
"""

import json
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastmcp.exceptions import ToolError

from src.security.output_sanitizer import OutputSanitizer

# the whole file tests the dormant external path (AC-ETDI-1.0.436 moved to Phase 2, v0.275)
pytestmark = pytest.mark.skip(reason="Phase 2 Client-side service: the external contract is dormant in the Admin MCP Service (ETDI v0.275, user decision B1 (a), 2026-11-30)")

_POINT = str(uuid.uuid5(uuid.NAMESPACE_URL, "ch-Building Web APIs with ASP.NET Core:ch38"))
assert _POINT.startswith("af03ca38-")
# the fixture's hydrate id, a real V005-shaped point id (tests/fixtures/uss_responses_oq95.json)
_FIXTURE_POINT = "6c6f761d-7636-5c94-8ae2-58a271eb6a74"


def _handler():
    from src.tools.uss_hydrate import create_handler

    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock()
    return create_handler(dispatcher, OutputSanitizer()), dispatcher


@pytest.mark.asyncio
@pytest.mark.parametrize("ids", [
    [_POINT], [_FIXTURE_POINT], [_POINT.upper()], [f"chapters_{_POINT}"], [f"code_chunks_{_FIXTURE_POINT}"],
    ["42"], ["ascii_diagrams_42"], ["opaque-looking", _POINT],
], ids=["uuid5", "fixture", "upper", "chapters_prefix", "code_chunks_prefix", "integer", "prefixed_integer", "mixed"])
async def test_external_hydrate_refuses_a_raw_point_id_and_never_calls_uss_rs(ids, tmp_path):
    handler, dispatcher = _handler()
    with pytest.raises(ToolError) as err:
        await handler(ids=ids)
    assert str(err.value) == "not_found"
    dispatcher.dispatch.assert_not_awaited()
    [entry] = [json.loads(line) for line in (tmp_path / "audit_errors.jsonl").read_text().splitlines()]
    assert entry["tool"] == "uss_hydrate" and entry["error_code"] == "not_found"
    assert "raw point id" in entry["error_detail"]


@pytest.mark.asyncio
async def test_an_id_that_is_not_a_point_id_still_reaches_uss_rs():
    handler, dispatcher = _handler()
    dispatcher.dispatch.return_value = MagicMock(body={"items": []}, status_code=200)
    await handler(ids=["not-a-point-id"])
    dispatcher.dispatch.assert_awaited_once()
