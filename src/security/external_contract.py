"""External result contract — ETDI-1.0 BEH-11.11 step 8 (v0.248, AC-ETDI-1.0.419/.420).

"mcp-gateway builds it from an explicit allowlist … a flat ordered list; each item a neutral id (step 3) plus a content
type (`chapter`, `passage`, `code_example`, `diagram` …) plus the step 3 kept content; … nothing else visible — no
score, rank, ring number or ring grouping, `edge_type` or `path_types`, hybrid score fields, `training_signal`,
`bridged_by` or `bridge_concepts`, `suggested_searches` reason or relevance, nor the score inside `secondary_tags`; the
`include_internal` query parameter retires from the external path; a traverse row is `id`, `label` plus `depth` only".

Step 3 kept content: "passage text, level (`granularity` plus `bloom_tier_level`), subdomain, KF plus the chapter
heading". Every item is rebuilt from the named fields below, so a field USS-RS adds later stays hidden unless it is
added here. USS-RS's own responses stay complete: they are the internal contract (step 7).

Ids are passed through as USS-RS sends them: they are neutral only when USS-RS runs with
``USS_NEUTRAL_ATTRIBUTION=true`` (step 3).

Not built here, OPEN in the design: the coarse result state (§9 OQ#94: field name, shape, partial counting — USS-RS
sends no partial signal today, §9 OQ#33 (a)); the shape chosen by the JWT tier (§9 OQ#99, .1692/.1693); the passage
cap plus result cap values (step 10).
"""

from __future__ import annotations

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

# Kept content, named once: output key ← the USS-RS field(s) it is read from, first present wins.
_KEPT: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("label", ("label",)),                                    # step 3 neutral label (neutral mode only)
    ("content", ("content",)),                                # passage text, code, diagram text
    ("chapter_title", ("chapter_title",)),                    # the chapter heading
    ("granularity", ("granularity",)),                        # level
    ("bloom_tier_level", ("bloom_tier_level",)),              # level
    ("subdomain", ("subdomain", "primary_subdomain")),
    ("knowledge_function", ("knowledge_function", "primary_kf")),
    ("language", ("language",)),                              # code examples
    ("diagram_type", ("diagram_type",)),                      # diagrams
    ("caption", ("caption",)),                                # diagrams
)
# The parts of a secondary tag that say what a result is (step 8: not its score).
_SECONDARY_TAG_KEPT: tuple[str, ...] = ("domain", "subdomain", "kf")

# Every key an external response may carry (the leak tests assert nothing outside it).
ALLOWED_KEYS: frozenset[str] = frozenset(
    {"results", "suggested_searches", "suggested_searches_heading", "id", "type", "depth", "concept", "error",
     "secondary_tags"} | {k for k, _ in _KEPT} | set(_SECONDARY_TAG_KEPT)
)


def outbound(payload: dict) -> dict:
    """The request a tool forwards to USS-RS: never `include_internal` (step 8)."""
    return {k: v for k, v in payload.items() if k not in _INTERNAL_REQUEST_KEYS}


def project(body: Any, collection: str = "") -> Any:
    """The external shape of a USS-RS response body (step 8). `collection` is the request's, a content-type hint."""
    if not isinstance(body, dict):
        return body
    if "error" in body and not any(k in body for k in ("results", "ring_0", "nodes", "items")):
        return {"error": body["error"]}
    if "ring_0" in body or "rings" in body:
        return _ring(body)
    if "nodes" in body:
        return {"results": [_traverse_row(n) for n in body.get("nodes") or [] if isinstance(n, dict)]}
    if "items" in body:
        return {"results": [_hydrated(i) for i in body.get("items") or [] if isinstance(i, dict)]}
    return {"results": _dedup(_item(r, collection) for r in body.get("results") or [] if isinstance(r, dict))}


def _ring(body: dict) -> dict:
    """Ring 0's hit (plus its context points), then each ring in ring order, then Ring 6, then diagrams and code
    examples — one flat list, ring numbers and grouping dropped."""
    ordered: list[dict] = []
    ring0 = body.get("ring_0") or {}
    for key in ("result", "best_passage", "book"):
        if isinstance(ring0.get(key), dict):
            ordered.append(_item(ring0[key]))
    rings = body.get("rings") or {}
    for ring in sorted(rings, key=lambda k: int(k)):
        ordered += [_item(r) for r in rings[ring] if isinstance(r, dict)]
    theory = body.get("underlying_theory") or {}
    ordered += [_item(t["result"]) for t in theory.get("results") or [] if isinstance(t.get("result"), dict)]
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


def _item(result: dict, collection: str = "") -> dict:
    """One result from an EnvelopeResult (fields at top level, the chapter heading in `metadata`) or a hit whose
    fields sit in `payload`."""
    sources = [result.get("payload") or {}, result, result.get("metadata") or {}]
    item: dict = {"id": result.get("id"), "type": _content_type(result, sources, collection)}
    for out_key, names in _KEPT:
        value = next((s[n] for s in sources for n in names if isinstance(s, dict) and s.get(n) is not None), None)
        if value is not None:
            item[out_key] = value
    tags = next((s["secondary_tags"] for s in sources if isinstance(s, dict) and isinstance(s.get("secondary_tags"), list)), None)
    if tags:
        item["secondary_tags"] = [{k: t[k] for k in _SECONDARY_TAG_KEPT if k in t} for t in tags if isinstance(t, dict)]
    return item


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
        out["chapter_title"] = item["title"]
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
