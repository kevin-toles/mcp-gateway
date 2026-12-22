"""External result contract — ETDI-1.0 BEH-11.11 step 8 (v0.248, AC-ETDI-1.0.419/.420).

DORMANT since ETDI v0.275 (user decision B1 (a), 2026-11-30): mcp-gateway is the Admin MCP Service and returns the full
internal shape; nothing in the gateway calls this module. It stays, importable and tested, as the seed of the Phase 2
Client-side service. Its error and audit safety moved to src.security.tool_errors, which is live.

"mcp-gateway builds it from an explicit allowlist … a flat ordered list; each item a neutral id (step 3) plus a content
type (`chapter`, `passage`, `code_example`, `diagram` …) plus the step 3 kept content; … nothing else visible — no
score, rank, ring number or ring grouping, `edge_type` or `path_types`, hybrid score fields, `training_signal`,
`bridged_by` or `bridge_concepts`, `suggested_searches` reason or relevance, nor the score inside `secondary_tags`; the
`include_internal` query parameter retires from the external path; a traverse row is `id`, `label` plus `depth` only".

Step 3 kept content: "passage text, level (`granularity` plus `bloom_tier_level`), subdomain, KF plus the chapter
heading" — the level is `granularity` only since §9 OQ#118 (c) (AC-ETDI-1.0.668, v0.657) retired `bloom_tier_level`.
Every item is rebuilt from the named fields below, so a field USS-RS adds later stays hidden unless it is added here.
USS-RS's own responses stay complete: they are the internal contract (step 7).

Ids are passed through as USS-RS sends them: they are neutral only when USS-RS runs with
``USS_NEUTRAL_ATTRIBUTION=true`` (step 3).

Not built here, OPEN in the design: the coarse result state (§9 OQ#94: field name, shape, partial counting — USS-RS
sends no partial signal today, §9 OQ#33 (a)); the shape chosen by the JWT tier (§9 OQ#99, .1692/.1693); the passage
cap plus result cap values (step 10).
"""

from __future__ import annotations

import contextvars
import json
import re
import uuid
from typing import Any

# Request keys that never leave the gateway (step 8: `include_internal` retires from the external path).
_INTERNAL_REQUEST_KEYS: frozenset[str] = frozenset({"include_internal"})

# Content type by collection (USS-RS hydrate's consumer-safe labels, `routes/hydrate.rs` map_collection_to_source);
# text collections take the unit's own `granularity`.
_TEXT_COLLECTIONS: frozenset[str] = frozenset({"chapters", "passages", "foundation_chapters", "scientific_chapters"})
_TYPE_BY_COLLECTION: dict[str, str] = {
    "code_chunks": "code_example",
    "textbook_code": "code_example",
    "ascii_diagrams": "diagram",
    "pattern_instances": "design_pattern",
    "code_good_patterns": "design_pattern",
    "code_bad_patterns": "design_pattern",
    "repo_concepts": "concept",
}

# The key the chapter heading reaches the agent under (AC-ETDI-1.0.520, v0.419; EXAMPLES.md spec gap 9). An
# implementation detail: USS-RS's own field name, the one the ring, hybrid and hydrate projections already emit.
CHAPTER_HEADING_KEY = "chapter_title"

# Kept content, named once: output key ← the USS-RS field(s) it is read from, first present wins.
_KEPT: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("label", ("label",)),                                    # step 3 neutral label (neutral mode only)
    ("content", ("content",)),                                # passage text, code, diagram text
    (CHAPTER_HEADING_KEY, ("chapter_title",)),                # the chapter heading (a hit's `title` is its book)
    ("granularity", ("granularity",)),                        # level
    ("subdomain", ("subdomain", "primary_subdomain")),
    ("knowledge_function", ("knowledge_function", "primary_kf")),
    ("language", ("language",)),                              # code examples
    ("diagram_type", ("diagram_type",)),                      # diagrams
    ("caption", ("caption",)),                                # diagrams
)
# The parts of a secondary tag that say what a result is (step 8: not its score).
_SECONDARY_TAG_KEPT: tuple[str, ...] = ("domain", "subdomain", "kf")
# A chapter classification's measured routing accuracy (AC-ETDI-1.0.778, §9 OQ#155 v1.213): first-place rate, its
# exact one-sided 95 percent lower bound, top-3 rate, held-out count plus the known misfiles, as USS-RS serves them on a
# chapter hit's payload (.3330/.3331). The anchor set's name is method and never crosses. Absent stays absent.
_ROUTING_ACCURACY_KEPT: tuple[str, ...] = ("top1", "top1_lower", "top3", "heldout_n", "known_misfiles")
# A known misfile entry's external part (BEH-11.11 step 3, f-5 v1.215 .3348/.3349): the subject area, the subjects its
# books are expected under plus since when; its `books` are book titles and never cross (the Admin path keeps them).
_MISFILE_KEPT: tuple[str, ...] = ("subject_area", "expected_subjects", "since")

# The keys a hybrid result may carry (AC-ETDI-1.0.520, BEH-11.11 step 8, v0.419): its id, content type, the step 3
# kept content plus secondary_tags without their score — what is left after step 3's removals (book title, author,
# publisher, ISBN, page range, edition and year, chapter_id, book_id, file-stem ids, similar_chapters, collection
# names) and §9 OQ#95's hidden fields (score, vector_score, graph_score, tier_boost_applied, term_match_count,
# focus_score, domain_filter_adjustment, similar_chapters_boost, subject_match, expansion_terms). Every hybrid item is
# filtered through it, so a field outside it never passes, even one a later edit of _item lets through.
HYBRID_VISIBLE_KEYS: frozenset[str] = frozenset({"id", "type", "secondary_tags", "routing_accuracy"} | {k for k, _ in _KEPT})

# Every key an external response may carry (the leak tests assert nothing outside it).
ALLOWED_KEYS: frozenset[str] = frozenset(
    {"results", "suggested_searches", "suggested_searches_heading", "id", "type", "depth", "concept", "error",
     "secondary_tags", "execution_status", "retrieval_outcome", "shelf", "routing_accuracy"} | {k for k, _ in _KEPT}
    | set(_SECONDARY_TAG_KEPT) | set(_ROUTING_ACCURACY_KEPT)
)


def outbound(payload: dict) -> dict:
    """The request a tool forwards to USS-RS: never `include_internal` (step 8)."""
    return {k: v for k, v in payload.items() if k not in _INTERNAL_REQUEST_KEYS}


# Coarse external errors by HTTP status (step 8, v0.252: "an error reaches the agent as a coarse external error naming
# no implementation detail"). No vocabulary is decided; this is the conventional set, built pending a decision.
# Error and audit safety moved to src.security.tool_errors (B1 (a), v0.275) and stays live there; re-exported for this
# dormant module's own code and tests.
from src.security.tool_errors import (  # noqa: E402,F401
    COARSE_HTTP_STATUS, HANDLER_TOOLS as EXTERNAL_TOOLS, _audit_error, _audit_log_path, _audit_outcome, _caller,
    _CALL_REQUEST_ID, _mcp_message_ids, _pydantic_cause, _request_context, _validation_text, begin_call, coarse_error,
    coarse_errors, end_call, validation_error_middleware,
)


# The external vocabulary (§9 OQ#103 plus its FOLLOW-UP, v0.421): the eight error codes — the seven plus `timeout`,
# shared with the Admin path — and the status-only `partial`, which is never an error: a 200 whose execution_status is
# "partial" keeps its projected results, no_results included, and says partial (§9 OQ#94, v0.366: "show partial
# results"); which source failed (`failed_sources`) stays hidden.
STATUS_ONLY_CODES: frozenset[str] = frozenset({"partial"})
EXTERNAL_CODES: frozenset[str] = frozenset(COARSE_HTTP_STATUS) | STATUS_ONLY_CODES


_RAW_POINT_ID = re.compile(
    r"^(?:[a-z0-9_]+_)?(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9]+)$", re.I)


def refuse_raw_point_ids(ids: list[str], tool: str) -> None:
    """Fail the call ``not_found`` when any id is a raw Qdrant point id (AC-ETDI-1.0.436, BEH-11.11 step 8, v0.257).

    Point ids are uuid5 of the tier key (BEH-08.02 step 2), so they are computable; until the opaque-id table of §9
    OQ#96 (b) exists the external path accepts none — bare, or ``{collection}_{point id}`` (the forms USS-RS
    ``/v1/hydrate`` resolves). Qdrant point ids are UUIDs or unsigned integers. ``not_found`` is what an unknown id
    gets, so the refusal tells a caller nothing about the id; what was refused is audit-logged."""
    from fastmcp.exceptions import ToolError

    raw = [i for i in ids if isinstance(i, str) and _RAW_POINT_ID.match(i.strip())]
    if raw:
        _audit_error(tool, 404, "not_found", {"refused": "raw point id on the external path", "ids": raw})
        raise ToolError("not_found")


def project(body: Any, collection: str = "", status_code: int = 200, tool: str = "") -> Any:
    """The external shape plus the two visible status words (OQ#94, AC-ETDI-1.0.495) when the backend sent them;
    the internal ``status_contract`` marker never crosses."""
    out = _project(body, collection, status_code, tool)
    if isinstance(body, dict) and isinstance(out, dict) and "error" not in out:
        out.update({k: body[k] for k in ("execution_status", "retrieval_outcome") if k in body})
    return out


def _project(body: Any, collection: str = "", status_code: int = 200, tool: str = "") -> Any:
    """The external shape of a USS-RS response body (step 8). `collection` is the request's, a content-type hint;
    an error status (or an error body with no results) becomes a coarse error, its text audit-logged."""
    is_error_body = isinstance(body, dict) and "error" in body and not any(
        k in body for k in ("results", "ring_0", "nodes", "items"))
    if status_code >= 400 or is_error_body:
        coarse = coarse_error(status_code if status_code >= 400 else 500)
        _audit_error(tool, status_code, coarse, body)
        return {"error": coarse}
    if not isinstance(body, dict):
        return body
    if "ring_0" in body or "rings" in body:
        return _ring(body)
    if "nodes" in body:
        return {"results": [_traverse_row(n) for n in body.get("nodes") or [] if isinstance(n, dict)]}
    if "items" in body:
        return {"results": [_hydrated(i) for i in body.get("items") or [] if isinstance(i, dict)]}
    return {"results": _dedup(_hybrid_item(r, collection) for r in body.get("results") or [] if isinstance(r, dict))}


def _ring(body: dict) -> dict:
    """Ring 0's hit (plus its context points), then the other shelf's hit (plus its context points), then each ring in
    ring order, then Ring 6, then diagrams and code examples — one flat list, ring numbers and grouping dropped; each
    ring-search item keeps its `shelf` (ETDI-1.0.3247, AC-ETDI-1.0.769, BEH-11.08 steps 4a/4b)."""
    ordered: list[dict] = []
    for hit in (body.get("ring_0") or {}, body.get("ring_0_other_shelf") or {}):
        for key in ("result", "best_passage", "book"):
            if isinstance(hit.get(key), dict):
                ordered.append(_ring_item(hit[key]))
    rings = body.get("rings") or {}
    for ring in sorted(rings, key=lambda k: int(k)):
        ordered += [_ring_item(r) for r in rings[ring] if isinstance(r, dict)]
    theory = body.get("underlying_theory") or {}
    ordered += [_ring_item(t["result"]) for t in theory.get("results") or [] if isinstance(t.get("result"), dict)]
    for extra in ("diagrams", "academic_code_examples"):
        ordered += [_item(r) for r in body.get(extra) or [] if isinstance(r, dict)]
    out: dict = {"results": _dedup(ordered)}
    suggestions = [{"concept": s["concept"]} for s in body.get("suggested_searches") or []
                   if isinstance(s, dict) and isinstance(s.get("concept"), str)]
    if suggestions:
        out["suggested_searches"] = suggestions
        if isinstance(body.get("suggested_searches_heading"), str):
            out["suggested_searches_heading"] = body["suggested_searches_heading"]
    return out


# A trailing page range on a kept heading (BEH-11.11 step 3, v0.257): "(pages 352-363)", "(page 7)", "(pp. 401-420)",
# any case, hyphen or en/em dash — the same rule as USS-RS neutral mode (attribution_policy.rs `without_page_range`).
_TRAILING_PAGE_RANGE = re.compile(r"^(?P<head>.*\S)\s*\((?:pages|page|pp\.|p\.)\s*\d+(?:\s*[-\u2013\u2014]\s*\d+)?\s*\)\s*$",
                                  re.I | re.S)


def _without_page_range(heading: Any) -> Any:
    """The heading without a trailing page range; a page number inside its text, or a heading that is only a range,
    stays as it is."""
    if not isinstance(heading, str):
        return heading
    m = _TRAILING_PAGE_RANGE.match(heading)
    return m.group("head") if m else heading


def _item(result: dict, collection: str = "") -> dict:
    """One result from an EnvelopeResult (fields at top level, the chapter heading in `metadata`) or a hit whose
    fields sit in `payload`."""
    sources = [result.get("payload") or {}, result, result.get("metadata") or {}]
    item: dict = {"id": result.get("id"), "type": _content_type(result, sources, collection)}
    for out_key, names in _KEPT:
        value = next((s[n] for s in sources for n in names if isinstance(s, dict) and s.get(n) is not None), None)
        if value is not None:
            item[out_key] = _without_page_range(value) if out_key == "chapter_title" else value
    tags = next((s["secondary_tags"] for s in sources if isinstance(s, dict) and isinstance(s.get("secondary_tags"), list)), None)
    if tags:
        item["secondary_tags"] = [{k: t[k] for k in _SECONDARY_TAG_KEPT if k in t} for t in tags if isinstance(t, dict)]
    accuracy = next((s["routing_accuracy"] for s in sources
                     if isinstance(s, dict) and isinstance(s.get("routing_accuracy"), dict)), None)
    if accuracy is not None:
        kept = {k: accuracy[k] for k in _ROUTING_ACCURACY_KEPT if k in accuracy}
        if isinstance(kept.get("known_misfiles"), list):
            kept["known_misfiles"] = [{k: m[k] for k in _MISFILE_KEPT if k in m}
                                      for m in kept["known_misfiles"] if isinstance(m, dict)]
        item["routing_accuracy"] = kept
    return item


def _ring_item(result: dict) -> dict:
    """A ring-search result: `_item` plus the shelf USS-RS labelled it with ("software" / "theory"), when present."""
    item = _item(result)
    if result.get("shelf") in ("software", "theory"):
        item["shelf"] = result["shelf"]
    return item


def _hybrid_item(result: dict, collection: str) -> dict:
    """A hybrid hit, passing only HYBRID_VISIBLE_KEYS (AC-ETDI-1.0.520)."""
    return {k: v for k, v in _item(result, collection).items() if k in HYBRID_VISIBLE_KEYS}


def _content_type(result: dict, sources: list, collection: str) -> str:
    coll = result.get("collection") or collection
    if coll in _TYPE_BY_COLLECTION:
        return _TYPE_BY_COLLECTION[coll]
    granularity = next((s.get("granularity") for s in sources if isinstance(s, dict) and s.get("granularity")), None)
    if granularity:
        return granularity
    payload = result.get("payload") or {}
    if "diagram_type" in payload:
        return "diagram"
    if "language" in payload:
        return "code_example"
    return "chapter" if coll in _TEXT_COLLECTIONS else "reference"


def _traverse_row(node: dict) -> dict:
    """Step 8 / §9 OQ#83 (re-decided v0.248): a traverse row is `id`, `label` plus `depth` only."""
    return {k: node[k] for k in ("id", "label", "depth") if k in node}


def _hydrated(item: dict) -> dict:
    """A hydrate item: its id, content type (USS-RS's `source` label), text plus chapter heading (`title`)."""
    out: dict = {"id": item.get("chunk_id"), "type": item.get("source") or "reference"}
    if item.get("content") is not None:
        out["content"] = item["content"]
    if item.get("title") is not None:
        out["chapter_title"] = _without_page_range(item["title"])
    return out


def _dedup(items) -> list[dict]:
    seen: set = set()
    out: list[dict] = []
    for item in items:
        if item.get("id") in seen:
            continue
        seen.add(item.get("id"))
        out.append(item)
    return out
