"""ETDI-1.0.2483 RED (AC-ETDI-1.0.584, v0.531, A/P3 sibling): graph_query results never carry the seeding signature
properties.

Design lines (ETDI-1.0 WBS v0.531): AC-ETDI-1.0.584 "mcp-gateway graph_query results never carry signature properties";
verification "a graph_query result from a fake backend holding signature properties reaches the client without them";
.2483 "Must fail if a graph_query result carries any of the five signature properties"; .2484 "the gateway applies the
default denylist if the upstreams do not already guarantee it (the test decides)". The backend here is a fake that
still holds them — a USS built before .2480/.2482, or any future upstream — so the gateway drops them itself.
uss_graph_query forwards to the same USS-RS /v1/graph/query route, so it is held to the same rule.

The five (content_sha256, minhash_doc, minhash_params on Book; minhash, words on Chapter) are internal pipeline fields
ai-platform-data's V007 writes for the seeding preflight. Both upstreams answer {"records": [<row>...], ...}, each row
keyed by the caller's columns; a column's node or map loses the five at any depth, the column names stay.
Run with .venv/bin/python (fastmcp pin). No backend is called: the dispatcher is a fake.
"""
from __future__ import annotations

from typing import Any

import pytest

from src.security.output_sanitizer import OutputSanitizer
from src.security import signature_filter
from src.tool_dispatcher import DispatchResult
from src.tools import graph_operation

FIVE = {"content_sha256", "minhash_doc", "minhash_params", "minhash", "words"}
BOOK = {"book_id": "ddia", "title": "DDIA", "content_sha256": "ab12", "minhash_doc": [3, 1, 4],
        "minhash_params": [5, 128, 7]}
CHAPTER = {"chapter_id": "ddia:ch1", "has_text": True, "minhash": [2, 7], "words": 812}
UPSTREAM = {"records": [{"b": BOOK, "c": CHAPTER, "cs": [CHAPTER], "m": {"book": BOOK, "hops": 2}}], "count": 1}
EXPECTED = {"records": [{"b": {"book_id": "ddia", "title": "DDIA"},
                         "c": {"chapter_id": "ddia:ch1", "has_text": True},
                         "cs": [{"chapter_id": "ddia:ch1", "has_text": True}],
                         "m": {"book": {"book_id": "ddia", "title": "DDIA"}, "hops": 2}}], "count": 1}


class _FakeDispatcher:
    def __init__(self, body: dict) -> None:
        self.body = body
        self.calls: list[tuple[str, dict]] = []

    async def dispatch(self, tool: str, payload: dict) -> DispatchResult:
        self.calls.append((tool, payload))
        return DispatchResult(status_code=200, body=self.body, headers={}, elapsed_ms=1.0)


def test_the_default_denylist_is_the_five_signature_properties() -> None:
    assert signature_filter.SIGNATURE_PROPERTIES == FIVE


# ETDI-1.0.2988 (AC-ETDI-1.0.730, OQ#125 option 4): graph_query and uss_graph_query are retired; their replacement,
# graph_operation, is held to the same rule.
@pytest.mark.parametrize("module,call", [
    (graph_operation, lambda h: h(operation="chapter_lookup", params={"chapter_id": "ddia:ch1"})),
], ids=["graph_operation"])
async def test_a_result_from_a_backend_holding_signatures_reaches_the_client_without_them(module, call) -> None:
    import copy
    dispatcher = _FakeDispatcher(copy.deepcopy(UPSTREAM))
    handler = module.create_handler(dispatcher, OutputSanitizer())
    assert await call(handler) == EXPECTED
    assert dispatcher.calls and dispatcher.calls[0][0] == module.TOOL_NAME


async def test_a_column_the_caller_named_stays() -> None:
    """The denylist reaches into a column's node or map, never the row's own column names."""
    dispatcher = _FakeDispatcher({"records": [{"words": 812, "m": {"minhash_count": 1}}], "count": 1})
    handler = graph_operation.create_handler(dispatcher, OutputSanitizer())
    assert await handler(operation="chapter_lookup", params={"chapter_id": "ddia:ch1"}) == {
        "records": [{"words": 812, "m": {"minhash_count": 1}}], "count": 1}
