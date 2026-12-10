"""External contract — ETDI-1.0.1688/.1690/.1696 RED (AC-ETDI-1.0.419/.420), BEH-11.11 step 8 (v0.248).

Step 8: "a flat ordered list; each item a neutral id (step 3) plus a content type (`chapter`, `passage`,
`code_example`, `diagram` …) plus the step 3 kept content; … nothing else visible — no score, rank, ring number or ring
grouping, `edge_type` or `path_types`, hybrid score fields, `training_signal`, `bridged_by` or `bridge_concepts`,
`suggested_searches` reason or relevance, nor the score inside `secondary_tags`; the `include_internal` query parameter
retires from the external path; a traverse row is `id`, `label` plus `depth` only".

Responses are tests/fixtures/uss_responses_oq95.json: USS-RS serde shapes filled with real data (oq95 measure on the
BM25-POC vectors, the V005 chapter payload, a V016 diagram point, the hydrate fixture, OQ#83 traverse rows); its
`_filler` lists the few internal fields with no real value, present only so their absence can be asserted.
"""

import copy
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.security.output_sanitizer import OutputSanitizer

FIXTURE = json.loads((Path(__file__).parents[2] / "fixtures" / "uss_responses_oq95.json").read_text())

# Step 8's list, by the field names USS-RS serialises (unified-search-rs @ 1ede7c3, oq95 README §2).
FORBIDDEN = {
    "score", "rank", "rings", "ring_0", "ring_level", "edge_type", "path_types", "provenance_chain",
    "provenance_chains", "cascade_provenance", "tier_widened", "similar_chapters",
    "vector_score", "graph_score", "tier_boost_applied", "term_match_count", "focus_score", "focus_area_applied",
    "domain_filter_adjustment", "similar_chapters_boost", "subject_match", "expansion_terms", "expanded_query",
    "graph_metadata", "tier", "alpha", "retrieval_mode", "area_expansion", "latency_ms",
    "training_signal", "bridged_by", "bridge_concepts", "relevance", "reason", "coverage", "coordinates",
    "score_breakdown", "include_internal",
    # step 3 source identity (the allowlist must not let a citation through either)
    "book_title", "chapter_id", "collection", "metadata", "title", "book_id", "text_id", "author",
}


def _keys(v, out):
    if isinstance(v, dict):
        for k, x in v.items():
            out.add(k)
            _keys(x, out)
    elif isinstance(v, list):
        for x in v:
            _keys(x, out)
    return out


# ── .1688: a ring response becomes a flat ordered list ────────────────────


def test_a_ring_response_becomes_one_flat_ordered_list_with_every_internal_field_absent():
    from src.security.external_contract import ALLOWED_KEYS, project

    ring = FIXTURE["ring"]
    out = project(copy.deepcopy(ring))
    expected_ids = ([ring["ring_0"]["result"]["id"]] + [r["id"] for r in ring["rings"]["2"]]
                    + [ring["diagrams"][0]["id"]])   # Ring 6's result is a Ring 2 chapter: kept once, first place
    assert [r["id"] for r in out["results"]] == expected_ids
    keys = _keys(out, set())
    assert not keys & FORBIDDEN, sorted(keys & FORBIDDEN)
    assert keys <= ALLOWED_KEYS, sorted(keys - ALLOWED_KEYS)


def test_each_ring_item_names_its_content_type_plus_the_step3_kept_content():
    from src.security.external_contract import project

    out = project(copy.deepcopy(FIXTURE["ring"]))
    hit, diagram = out["results"][0], out["results"][-1]
    payload = FIXTURE["ring"]["ring_0"]["result"]
    assert (hit["type"], hit["granularity"], hit["subdomain"], hit["knowledge_function"]) == (
        "chapter", "chapter", payload["subdomain"], payload["knowledge_function"])
    assert hit["secondary_tags"] == [{k: t[k] for k in ("domain", "subdomain", "kf")} for t in payload["secondary_tags"]]
    assert (diagram["type"], diagram["content"]) == ("diagram", FIXTURE["ring"]["diagrams"][0]["payload"]["content"])


def test_suggested_searches_keep_their_concept_only():
    from src.security.external_contract import project

    out = project(copy.deepcopy(FIXTURE["ring"]))
    assert out["suggested_searches"] == [{"concept": "grpc"}]


def test_a_hybrid_response_keeps_order_plus_passage_text_without_scores_or_the_book_title():
    from src.security.external_contract import project

    hybrid = FIXTURE["hybrid"]
    out = project(copy.deepcopy(hybrid), collection="chapters")
    assert [r["id"] for r in out["results"]] == [r["id"] for r in hybrid["results"]]
    first = out["results"][0]
    assert (first["type"], first["content"], first["chapter_title"]) == (
        "chapter", hybrid["results"][0]["payload"]["content"], hybrid["results"][0]["payload"]["chapter_title"])
    assert not _keys(out, set()) & FORBIDDEN


def test_a_hydrate_item_keeps_its_text_plus_chapter_heading_not_its_relevance():
    from src.security.external_contract import project

    item = FIXTURE["hydrate"]["items"][0]
    assert project(copy.deepcopy(FIXTURE["hydrate"])) == {"results": [
        {"id": item["chunk_id"], "type": "reference", "content": item["content"], "chapter_title": item["title"]}]}


# ── .1696: a traverse row is id, label, depth ─────────────────────────────


def test_a_traverse_row_with_path_types_comes_out_as_id_label_depth():
    from src.security.external_contract import project

    nodes = FIXTURE["traverse"]["nodes"]
    assert any(n["path_types"] for n in nodes)
    assert project(copy.deepcopy(FIXTURE["traverse"])) == {
        "results": [{"id": n["id"], "label": n["label"], "depth": n["depth"]} for n in nodes]}


# ── .1690: include_internal never reaches USS-RS ──────────────────────────


def test_include_internal_on_a_request_never_reaches_uss_rs():
    from src.security.external_contract import outbound

    assert outbound({"q": "REST vs gRPC", "include_internal": "true", "scope": "se"}) == {"q": "REST vs gRPC", "scope": "se"}


# ── every external tool: no listed field, nothing outside the allowlist ───

_EXTERNAL_TOOLS = [
    ("uss_ring_search", {"q": FIXTURE["query"]}, "ring"),
    ("semantic_search", {"query": FIXTURE["query"]}, "hybrid"),
    ("hybrid_search", {"query": FIXTURE["query"]}, "hybrid"),
    ("knowledge_search", {"query": FIXTURE["query"]}, "hybrid"),
    ("knowledge_refine", {"query": FIXTURE["query"]}, "hybrid"),
    ("search_in", {"query": FIXTURE["query"]}, "hybrid"),
    ("ask", {"query": FIXTURE["query"]}, "hybrid"),
    ("find_code_pattern", {"query": FIXTURE["query"]}, "hybrid"),
    ("pattern_search", {"query": FIXTURE["query"]}, "hybrid"),
    ("diagram_search", {"query": FIXTURE["query"]}, "hybrid"),
    # the fixture's chunk_id is a raw point id, which the external path now refuses (A3 (ii),
    # test_external_hydrate_refuses_point_ids.py); a non-point id still reaches the (mocked) backend, so the projection runs
    ("uss_hydrate", {"ids": ["not-a-point-id"]}, "hydrate"),
    ("graph_traverse", {"start_nodes": [FIXTURE["traverse"]["start_node_id"]]}, "traverse"),
    ("uss_graph_traverse", {"start_node": FIXTURE["traverse"]["start_node_id"]}, "traverse"),
]


@pytest.mark.skip(reason="Phase 2 Client-side service: the external contract is dormant in the Admin MCP Service (ETDI v0.275, user decision B1 (a), 2026-11-30)")
@pytest.mark.parametrize(("tool", "kwargs", "body"), _EXTERNAL_TOOLS, ids=[t[0] for t in _EXTERNAL_TOOLS])
async def test_no_external_tool_returns_a_listed_field_or_sends_include_internal(tool, kwargs, body):
    import importlib

    from src.security.external_contract import ALLOWED_KEYS

    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(body=copy.deepcopy(FIXTURE[body]), status_code=200))
    handler = importlib.import_module(f"src.tools.{tool}").create_handler(dispatcher, OutputSanitizer())
    out = await handler(**kwargs)
    keys = _keys(out, set())
    assert not keys & FORBIDDEN, sorted(keys & FORBIDDEN)
    assert keys <= ALLOWED_KEYS, sorted(keys - ALLOWED_KEYS)
    for call in dispatcher.dispatch.await_args_list:
        assert "include_internal" not in (call.args[1] if len(call.args) > 1 else call.kwargs.get("payload", {}))


# ── The coarse state is not emitted yet (orchestrator 2026-11-29: "Don't emit "complete" or "nothing" from guesses") ─
# BEH-11.11 step 8 names "the coarse result state of §9 OQ#94 (complete, partial, nothing above the floor)", but no
# value can be computed honestly today: OQ#94 leaves its field name, shape plus partial counting OPEN, USS-RS sends no
# partial signal when a ring times out (§9 OQ#33 (a)), and `USS_RELEVANCE_FLOOR` has no measured value (step 10).
# This pins the absence, so adding the state is a deliberate change that edits this test.

_STATE_NAMES = {"state", "status", "result_state", "coarse_state", "complete", "partial"}


@pytest.mark.parametrize("body", ["ring", "hybrid", "hydrate", "traverse"])
def test_no_external_response_carries_a_coarse_state_yet(body):
    from src.security.external_contract import ALLOWED_KEYS, project

    out = project(copy.deepcopy(FIXTURE[body]), collection="chapters")
    assert not _keys(out, set()) & _STATE_NAMES
    assert not ALLOWED_KEYS & _STATE_NAMES


# ── .1728 (AC-ETDI-1.0.430): a USS-RS error reaches the agent coarse; its text goes to the audit log ────────────────
# BEH-11.11 step 8 (v0.252): "an error reaches the agent as a coarse external error naming no implementation detail —
# USS-RS's internal error text never passes through, its detail goes to the audit log". Bodies captured from the live
# unified-search-rs :8081 on 2026-11-29 (POST /v1/graph/query with a malformed Cypher, POST /v1/graph/traverse with an
# empty start and with a malformed relationship type; the 422 is axum's serde text as the dispatcher's _parse_body wraps
# a non-JSON body). The vocabulary is the conventional HTTP-status set, built pending a decision (orchestrator 2026-11-29).

_REAL_ERRORS = [
    (500, {"error": "Cypher execution failed: Cypher execution failed: Neo4j error `Neo.ClientError.Statement.SyntaxError`: "
                    "Invalid input 'RETURN': expected \")\", \"WHERE\", \"{\" or a parameter (line 1, column 18 (offset: 17))\n"
                    "\"MATCH (n:Chapter RETURN n\"\n                  ^"}, "internal_error", "Neo.ClientError"),
    (500, {"error": "Graph traversal failed: Graph traversal failed: Neo4j error `Neo.DatabaseError.General.UnknownError`: "
                    "Lexical error at line 1, column 175.  Encountered: <EOF> after : \"\""}, "internal_error", "Lexical error"),
    (400, {"error": "start_node_id must not be empty"}, "invalid_request", "start_node_id"),
    (422, {"error": "backend returned HTTP 422", "detail": "Failed to deserialize the JSON body into the target type: missing "
                    "field `retrieval_session_id` at line 1 column 47"}, "invalid_request", "retrieval_session_id"),
]


@pytest.mark.parametrize(("status", "body", "coarse", "detail"), _REAL_ERRORS, ids=["cypher", "traverse", "400", "422"])
def test_a_uss_rs_error_body_reaches_the_agent_coarse_with_its_text_in_the_audit_log(
        status, body, coarse, detail, tmp_path, monkeypatch):
    from src.security import external_contract, tool_errors

    log = tmp_path / "audit.jsonl"
    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(log))
    out = external_contract.project(copy.deepcopy(body), status_code=status, tool="graph_traverse")
    assert out == {"error": coarse}
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(e["tool"], e["status"], e["status_code"], e["error_code"]) for e in entries] == [
        ("graph_traverse", "error", status, coarse)]
    assert detail in entries[0]["error_detail"]


def test_the_coarse_vocabulary_follows_the_http_status():
    from src.security.external_contract import coarse_error

    assert {s: coarse_error(s) for s in (400, 401, 403, 404, 409, 422, 429, 500, 502, 503, 504)} == {
        400: "invalid_request", 401: "unauthorized", 403: "forbidden", 404: "not_found", 409: "invalid_request",
        422: "invalid_request", 429: "rate_limited", 500: "internal_error", 502: "unavailable", 503: "unavailable",
        504: "timeout"}   # ETDI-1.0.2332 (OQ#103 follow-up, v0.421): a backend timeout is `timeout`


# v0.706 correction (AC-ETDI-1.0.715, orchestrator 2026-12-10): coarse words are the dormant external contract's only;
# the Admin path fails with the internal detail, the audit keeps the coarse code.
async def test_an_admin_tool_fails_with_uss_rs_own_error_body(tmp_path, monkeypatch):
    from src.security import external_contract, tool_errors
    from src.tools import graph_traverse

    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(tmp_path / "audit.jsonl"))
    status, body, coarse, _ = _REAL_ERRORS[1]
    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(body=copy.deepcopy(body), status_code=status))
    from fastmcp.exceptions import ToolError

    # AC-ETDI-1.0.450: the error fails the call (ToolError, MCP is_error); AC-ETDI-1.0.715: with USS-RS's own body
    with pytest.raises(ToolError) as err:
        await graph_traverse.create_handler(dispatcher, OutputSanitizer())(start_nodes=["OAuth 2 in Action:ch19"])
    assert (err.value.status_code, err.value.body) == (status, body)
    assert "Lexical" in str(err.value)


# ── Dispatcher exceptions reach the agent coarse too (same bug class as AC-ETDI-1.0.430; ids from f-5) ──────────────
# BEH-11.11 step 8 (v0.252): "an error reaches the agent as a coarse external error naming no implementation detail".
# The dispatcher raises BackendUnavailableError ("Backend unavailable: <service> — <detail>", tool_dispatcher.py on
# 429/502/503/504 plus connection failures), ToolTimeoutError ("Tool '<tool>' timed out after <n>s") and
# CircuitOpenError ("Circuit open for '<backend>' — retry after <n>s"); their messages named the service. The tool call
# still fails (is_error, AC-8.3), carrying only the coarse code; the message goes to the audit entry's error_detail.

from src.core.errors import BackendUnavailableError, CircuitOpenError, ToolTimeoutError  # noqa: E402

_RAISED = [
    (BackendUnavailableError("unified-search-rs", "HTTP 503"), "unavailable", "unified-search-rs"),
    (BackendUnavailableError("unified-search-rs", "HTTP 429"), "rate_limited", "HTTP 429"),
    (BackendUnavailableError("unified-search-rs", "Connection refused"), "unavailable", "Connection refused"),
    (ToolTimeoutError("uss_ring_search", 30.0), "timeout", "timed out after 30.0s"),   # .2332 (v0.421)
    (CircuitOpenError("unified-search-rs", 12.5), "unavailable", "Circuit open for 'unified-search-rs'"),
]


@pytest.mark.parametrize(("exc", "coarse", "detail"), _RAISED, ids=["503", "429", "refused", "timeout", "circuit"])
# v0.706 correction (AC-ETDI-1.0.715, orchestrator 2026-12-10): coarse words are the dormant external contract's only;
# the Admin path fails with the internal detail, the audit keeps the coarse code.
async def test_a_dispatcher_exception_fails_the_admin_tool_with_its_detail(exc, coarse, detail, tmp_path,
                                                                            monkeypatch):
    from fastmcp.exceptions import ToolError

    from src.security import external_contract, tool_errors
    from src.tools import uss_ring_search

    log = tmp_path / "audit.jsonl"
    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(log))
    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(side_effect=exc)
    with pytest.raises(ToolError) as raised:
        await uss_ring_search.create_handler(dispatcher, OutputSanitizer())(q=FIXTURE["query"])
    assert str(raised.value) == str(exc)
    entry = json.loads(log.read_text().splitlines()[-1])
    assert (entry["tool"], entry["error_code"]) == ("uss_ring_search", coarse) and detail in entry["error_detail"]


# v0.706 correction (AC-ETDI-1.0.715, orchestrator 2026-12-10): coarse words are the dormant external contract's only;
# the Admin path fails with the internal detail, the audit keeps the coarse code.
async def test_the_admin_agent_sees_is_error_naming_the_service(tmp_path, monkeypatch):
    from fastmcp import Client

    from src.security import external_contract, tool_errors
    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(tmp_path / "audit.jsonl"))
    dispatcher = AsyncMock()
    dispatcher.dispatch = AsyncMock(side_effect=BackendUnavailableError("unified-search-rs", "HTTP 503"))
    server = create_mcp_server(ToolRegistry(Path(__file__).parents[3] / "config" / "tools.yaml"), dispatcher,
                               OutputSanitizer())
    async with Client(server) as client:
        result = await client.call_tool("uss_ring_search", {"q": FIXTURE["query"]}, raise_on_error=False)
    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert result.is_error, text
    assert "unified-search-rs" in text and "HTTP 503" in text, text


# ── .1734 (AC-ETDI-1.0.433, v0.255): an error_detail audit entry names who asked ────────────────────────────────────
# The contract's audit entry for a backend error carried no actor (tenant "", actor "", tier "", IP ""). It now reads
# the MCP call's own HTTP request (the POST /mcp/messages/ that OIDCAuthMiddleware authenticated): sub, tier, client IP
# plus X-Tenant-ID. Shape: main.py's OIDC middleware around the real create_mcp_server at /mcp on uvicorn, a real MCP
# handshake (initialize, notifications/initialized) then tools/call uss_ring_search whose backend raises 503.


def _serve_app(app):
    import socket
    import threading
    import time

    import uvicorn

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, lifespan="off", log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started
    return server, thread, f"http://127.0.0.1:{port}"


def test_an_error_audit_entry_carries_the_callers_sub_tier_tenant_and_ip(tmp_path, monkeypatch):
    import httpx
    from fastapi import FastAPI
    from unittest.mock import patch

    from src.core.config import Settings
    from src.security import external_contract, tool_errors
    from src.security.authn import OIDCAuthMiddleware
    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry
    from tests.unit.security.test_authn import AUDIENCE, ISSUER, JWKS_RESPONSE, _make_token

    log = tmp_path / "audit.jsonl"
    monkeypatch.setattr(tool_errors, "_audit_log_path", lambda: str(log))
    dispatcher = AsyncMock()
    dispatcher.dispatch = AsyncMock(side_effect=BackendUnavailableError("unified-search-rs", "HTTP 503"))
    mcp = create_mcp_server(ToolRegistry(Path(__file__).parents[3] / "config" / "tools.yaml"), dispatcher,
                            OutputSanitizer())
    app = FastAPI()
    app.mount("/mcp", mcp.http_app(transport="sse"))
    app.add_middleware(OIDCAuthMiddleware, settings=Settings(
        AUTH_ENABLED=True, OIDC_JWKS_URL="https://auth.example.com/.well-known/jwks.json",
        OIDC_ISSUER=ISSUER, OIDC_AUDIENCE=AUDIENCE))
    headers = {"Authorization": f"Bearer {_make_token({'sub': 'agent-7', 'tier': 'silver'})}", "X-Tenant-ID": "acme"}
    with patch("src.security.authn._fetch_jwks", new_callable=AsyncMock, return_value=JWKS_RESPONSE):
        server, thread, base = _serve_app(app)
        try:
            with httpx.stream("GET", f"{base}/mcp/sse", headers=headers, timeout=15) as sse:
                lines = sse.iter_lines()
                endpoint = next(line for line in lines if line.startswith("data:"))[len("data: "):]
                post = lambda body: httpx.post(f"{base}{endpoint}", headers=headers, json=body, timeout=10)
                post({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                    "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}})
                next(line for line in lines if line.startswith("data:") and '"id":1' in line)
                post({"jsonrpc": "2.0", "method": "notifications/initialized"})
                post({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                      "params": {"name": "uss_ring_search", "arguments": {"q": "REST vs gRPC"}}})
                reply = next(line for line in lines if line.startswith("data:") and '"id":2' in line)
        finally:
            server.should_exit = True
            thread.join(timeout=10)
    assert '"isError":true' in reply and "unified-search-rs" in reply, reply   # v0.706: Admin names the service
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    # the error-detail entry, plus (AC-ETDI-1.0.451) the call's outcome entry, both naming the caller
    [entry] = [e for e in entries if e["tool"] == "uss_ring_search"]
    [outcome] = [e for e in entries if e["tool"] == "mcp:tools/call:uss_ring_search"]
    assert (outcome["status"], outcome["error_code"]) == ("error", "unavailable"), outcome
    assert (outcome["actor_sub"], outcome["tier"], outcome["tenant_id"]) == ("agent-7", "silver", "acme"), outcome
    assert (entry["tool"], entry["error_code"]) == ("uss_ring_search", "unavailable")
    assert (entry["actor_sub"], entry["tier"], entry["tenant_id"], entry["source_ip"]) == (
        "agent-7", "silver", "acme", "127.0.0.1"), entry


# ── ETDI-1.0.1746 (AC-ETDI-1.0.437): an external heading carries no page range ─────────────────────────────────────
# BEH-11.11 step 3 (v0.257): "a kept heading's page range is stripped in neutral mode plus on the external path (… e.g.
# "Segment 38 (pages 352-363)" …)". The AC's test: "Segment 38 (pages 352-363) reads Segment 38 … on the external path in
# full mode" — USS-RS full mode serves the heading as stored, so the gateway strips it. Bodies: the fixture's hybrid,
# ring and hydrate shapes with that real heading (Building Web APIs with ASP.NET Core ch38, notes oq96-98-99).

_PAGED = "Segment 38 (pages 352-363)"


def test_an_external_heading_from_a_full_mode_result_carries_no_page_range():
    from src.security.external_contract import project

    hybrid = copy.deepcopy(FIXTURE["hybrid"])
    hybrid["results"][0]["payload"]["chapter_title"] = _PAGED
    assert project(hybrid, collection="chapters")["results"][0]["chapter_title"] == "Segment 38"

    hydrate = copy.deepcopy(FIXTURE["hydrate"])
    hydrate["items"][0]["title"] = _PAGED
    [item] = project(hydrate)["results"][:1]
    assert item["chapter_title"] == "Segment 38"

    ring = copy.deepcopy(FIXTURE["ring"])
    titled = [r for r in _ring_results(ring) if isinstance(r, dict)]
    for r in titled:
        (r.get("payload") or r)["chapter_title"] = _PAGED
    out = project(ring)["results"]
    assert out and all(i.get("chapter_title") in (None, "Segment 38") for i in out), out
    assert any(i.get("chapter_title") == "Segment 38" for i in out), out


def test_a_page_number_inside_a_heading_or_the_passage_text_stays():
    from src.security.external_contract import project

    hybrid = copy.deepcopy(FIXTURE["hybrid"])
    hybrid["results"][0]["payload"]["chapter_title"] = "Tables 1-3 (pages 7,8), Tables 4-7"
    hybrid["results"][0]["payload"]["content"] = "see Segment 38 (pages 352-363)"
    [first] = project(hybrid, collection="chapters")["results"][:1]
    assert first["chapter_title"] == "Tables 1-3 (pages 7,8), Tables 4-7"
    assert first["content"] == "see Segment 38 (pages 352-363)"


def _ring_results(ring: dict) -> list:
    found = [ring["ring_0"].get("result")] if isinstance(ring.get("ring_0"), dict) else []
    for rows in (ring.get("rings") or {}).values():
        found += rows if isinstance(rows, list) else []
    return [r for r in found if r]


# ── ETDI-1.0.1778 (AC-ETDI-1.0.448, v0.264): an MCP validation error names no internal class, input value or URL ─────
# Measured live 2026-11-29 (notes oq108-validation-errors-2026-11-29): semantic_search top_k=0 came back as
# "1 validation error for SemanticSearchInput / top_k / … [type=greater_than_equal, input_value=0, input_type=int] / For
# further information visit https://errors.pydantic.dev/…". Whatever §9 OQ#108 decides, the class name, the echoed input
# plus the validation library's URL never reach the agent; the parameter plus its rule keep their shape until then.

@pytest.mark.parametrize(("tool", "args", "named", "rule"), [
    ("semantic_search", {"query": "fencing tokens", "top_k": 0}, "top_k", "greater than or equal to 1"),  # the handler's model
    ("uss_hydrate", {}, "ids", "Missing required argument"),                       # FastMCP's own argument check
    ("semantic_search", {"query": "fencing tokens", "top_k": "many"}, "top_k", "valid integer"),
], ids=["model_rule", "missing_argument", "wrong_type"])
async def test_an_mcp_validation_error_names_no_internal_class_input_value_or_url(tool, args, named, rule):
    from fastmcp import Client

    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock()
    server = create_mcp_server(ToolRegistry(Path(__file__).parents[3] / "config" / "tools.yaml"), dispatcher, OutputSanitizer())
    async with Client(server) as client:
        result = await client.call_tool(tool, args, raise_on_error=False)
    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert result.is_error, text
    for leak in ("SemanticSearchInput", "call[", "input_value", "input_type", "pydantic", "https://", "[type="):
        assert leak not in text, f"{leak!r} in {text!r}"
    assert named in text and rule in text, text
    dispatcher.dispatch.assert_not_awaited()


# ── ETDI-1.0.1782 (AC-ETDI-1.0.450, v0.264): every failed MCP call is is_error, a projected backend error included ─────
# Measured live 2026-11-29 (notes oq108-validation-errors-2026-11-29): graph_traverse with relationship_types
# ["SIMILAR_TO'"] got USS-RS's 400 and came back as is_error false with body {"error": "invalid_request"}, while a
# validation error came back is_error true. The backend body is the live one; its text still goes only to the audit log.

async def test_a_projected_backend_error_is_an_mcp_error():
    from fastmcp import Client

    from src.server import create_mcp_server
    from src.tool_registry import ToolRegistry

    real_400 = {"error": "relationship_types: 'SIMILAR_TO'' is not a relationship type the graph holds"}
    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(body=real_400, status_code=400))
    server = create_mcp_server(ToolRegistry(Path(__file__).parents[3] / "config" / "tools.yaml"), dispatcher, OutputSanitizer())
    async with Client(server) as client:
        result = await client.call_tool("graph_traverse", {"start_nodes": ["Building Web APIs with ASP.NET Core:ch38"],
                                                           "relationship_types": ["SIMILAR_TO'"]}, raise_on_error=False)
    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert result.is_error, text
    assert "relationship type" in text and '"status_code": 400' in text, text   # v0.706: Admin keeps USS-RS's body


# ── ETDI-1.0.2330 (AC-ETDI-1.0.520, v0.419): the hybrid visible-key allow-list plus the named chapter-heading key ─────
# BEH-11.11 step 8 (Phase 2, dormant since v0.275): a hybrid result passes only an explicit list of visible keys — the
# keys left after step 3's removals and §9 OQ#95's hidden fields — and the chapter heading reaches the agent under one
# named key (json-response-examples-2026-12-05/EXAMPLES.md spec gap 9: "the chapter heading has no named key").

# Step 3 (neutral mode) removes source identity: book title (a hit's `title` is its book), author, publisher, ISBN,
# page range, edition and year fields, chapter_id, book_id, every file-stem id, similar_chapters targets, collection names.
_STEP3_REMOVED = {"title", "book_title", "author", "publisher", "isbn", "page_range", "pages", "edition",
                  "publication_year", "copyright_year", "year", "chapter_id", "book_id", "text_id",
                  "parent_chapter_id", "span_id", "pg_id", "parent_passage_id", "similar_chapters", "collection"}
# §9 OQ#95: the hybrid SearchResultItem's fields moved to the hidden part, plus the response's expansion_terms.
_OQ95_HIDDEN = {"score", "vector_score", "graph_score", "tier_boost_applied", "term_match_count", "focus_score",
                "domain_filter_adjustment", "similar_chapters_boost", "subject_match", "expansion_terms"}
# Payload fields of the real V005 chapter (fixture) that are internal classification data, never named visible.
_PAYLOAD_INTERNAL = {"ambiguity_index", "classification_source", "classification_status", "cross_domain_signals",
                     "diverges_from_parent", "domain_scores", "embedding_dim", "embedding_model", "keywords",
                     "kf_scores", "number", "primary_confidence", "subdomain_scores", "summary", "taxonomy_version",
                     "concepts", "graph_metadata", "focus_area_applied", "tier"}


def _hybrid_with_every_field() -> dict:
    """The real hybrid response, its first hit also carrying every step 3 field and a key USS-RS might add later."""
    body = copy.deepcopy(FIXTURE["hybrid"])
    hit = body["results"][0]
    hit["payload"].update({"author": "A. Author", "publisher": "P", "isbn": "978-0", "page_range": "1-20",
                           "edition": "2", "publication_year": 2020, "book_id": "bk-x", "parent_chapter_id": "ch-x",
                           "similar_chapters": [{"chapter_id": "ch-y"}], "collection": "chapters",
                           "a_field_uss_rs_adds_later": "must stay hidden"})
    hit["a_top_level_field_added_later"] = 1
    return body


def test_the_hybrid_visible_keys_are_an_explicit_list_disjoint_from_the_removed_and_hidden_fields():
    from src.security.external_contract import CHAPTER_HEADING_KEY, HYBRID_VISIBLE_KEYS

    assert isinstance(HYBRID_VISIBLE_KEYS, frozenset) and HYBRID_VISIBLE_KEYS
    assert not HYBRID_VISIBLE_KEYS & (_STEP3_REMOVED | _OQ95_HIDDEN | _PAYLOAD_INTERNAL)
    assert {"id", "type", "content", CHAPTER_HEADING_KEY} <= HYBRID_VISIBLE_KEYS


def test_every_hybrid_result_passes_only_listed_keys():
    """Mutation: an unlisted key passing (a field USS-RS adds later, or a removed one) turns this red."""
    from src.security.external_contract import HYBRID_VISIBLE_KEYS, project

    out = project(_hybrid_with_every_field(), collection="chapters", tool="hybrid_search")
    assert len(out["results"]) == len(FIXTURE["hybrid"]["results"])
    for item in out["results"]:
        assert set(item) <= HYBRID_VISIBLE_KEYS, sorted(set(item) - HYBRID_VISIBLE_KEYS)
    found = _keys(out, set())
    assert not found & (_STEP3_REMOVED | _OQ95_HIDDEN | _PAYLOAD_INTERNAL), sorted(
        found & (_STEP3_REMOVED | _OQ95_HIDDEN | _PAYLOAD_INTERNAL))
    assert "a_field_uss_rs_adds_later" not in found and "a_top_level_field_added_later" not in found
    assert "must stay hidden" not in json.dumps(out) and "A. Author" not in json.dumps(out)


def test_the_chapter_heading_reaches_the_agent_under_the_named_key_and_the_book_title_never_does():
    from src.security.external_contract import CHAPTER_HEADING_KEY, project

    body = copy.deepcopy(FIXTURE["hybrid"])
    hit = body["results"][0]["payload"]
    hit["chapter_title"] = "Segment 38 (pages 352-363)"
    out = project(body, collection="chapters", tool="hybrid_search")

    first = out["results"][0]
    assert first[CHAPTER_HEADING_KEY] == "Segment 38", "the heading, its page range stripped (step 3, v0.257)"
    assert hit["title"] not in json.dumps(out), "the payload's title is the book title (step 3 removes it)"


def test_the_allow_list_and_the_heading_key_are_the_ones_the_response_wide_list_permits():
    from src.security.external_contract import ALLOWED_KEYS, CHAPTER_HEADING_KEY, HYBRID_VISIBLE_KEYS

    assert HYBRID_VISIBLE_KEYS <= ALLOWED_KEYS
    assert CHAPTER_HEADING_KEY in ALLOWED_KEYS


# ── ETDI-1.0.2332 (AC-ETDI-1.0.430 reopened, OQ#103 FOLLOW-UP, v0.421): partial is a status, timeout an error ──────────
# OQ#94 (v0.366): a search that did not complete "is shown to end users as partial, never as an empty 'no results'"
# (user: "strip them, and show partial results"). So `partial` never becomes {"error": "partial"}: a 200 with
# execution_status "partial" keeps its projected results, no_results included; which source failed stays hidden.
# A backend timeout is the error `timeout` (shared vocabulary, tests/unit/security/test_tool_errors.py).


def _partial(body: dict, outcome: str) -> dict:
    return {**copy.deepcopy(body), "execution_status": "partial", "retrieval_outcome": outcome,
            "failed_sources": ["chapters"]}


@pytest.mark.parametrize("name", ["hybrid", "ring"])
def test_a_partial_answer_keeps_its_results_and_says_partial(name):
    from src.security.external_contract import project

    complete = project({**copy.deepcopy(FIXTURE[name]), "execution_status": "complete",
                        "retrieval_outcome": "results"}, collection="chapters")
    out = project(_partial(FIXTURE[name], "results"), collection="chapters")

    assert "error" not in out
    assert out["results"] == complete["results"] and out["results"]
    assert (out["execution_status"], out["retrieval_outcome"]) == ("partial", "results")
    assert "failed_sources" not in _keys(out, set()) and "chapters" not in json.dumps(
        {k: v for k, v in out.items() if k != "results"}), "which source failed stays hidden (OQ#94)"


def test_a_partial_answer_with_no_results_is_partial_never_an_error_or_a_bare_empty():
    from src.security.external_contract import project

    out = project(_partial({"results": [], "total": 0}, "no_results"), collection="chapters")
    assert out == {"results": [], "execution_status": "partial", "retrieval_outcome": "no_results"}


def test_the_external_vocabulary_is_the_eight_error_codes_plus_the_partial_status():
    from src.security.external_contract import COARSE_HTTP_STATUS, EXTERNAL_CODES, STATUS_ONLY_CODES

    assert STATUS_ONLY_CODES == {"partial"}
    assert EXTERNAL_CODES == set(COARSE_HTTP_STATUS) | STATUS_ONLY_CODES and len(EXTERNAL_CODES) == 9
    assert {"timeout", "partial"} <= EXTERNAL_CODES and not STATUS_ONLY_CODES & set(COARSE_HTTP_STATUS)


def test_a_uss_rs_504_reaches_the_external_agent_as_timeout():
    from src.security.external_contract import project

    assert project({"error": "ring 1 timed out after 30000 ms"}, status_code=504, tool="uss_ring_search") == {
        "error": "timeout"}
