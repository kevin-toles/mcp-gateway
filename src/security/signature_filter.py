"""The seeding signature properties no graph_query answer carries (ETDI-1.0.2483/.2484, AC-ETDI-1.0.584, v0.531).

content_sha256, minhash_doc, minhash_params (Book) plus minhash, words (Chapter) are internal pipeline fields
ai-platform-data's V007 writes for the seeding preflight. The upstreams drop them too (USS-RS rows_json, .2480; Python
USS, .2482); the gateway does not rely on that.
"""
from __future__ import annotations

from typing import Any

SIGNATURE_PROPERTIES: frozenset[str] = frozenset(
    {"content_sha256", "minhash_doc", "minhash_params", "minhash", "words"})


def _drop(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _drop(v) for k, v in value.items() if k not in SIGNATURE_PROPERTIES}
    if isinstance(value, list):
        return [_drop(v) for v in value]
    return value


def without_signatures(body: Any) -> Any:
    """`body` with every record's column values cleaned at any depth; the row's column names, plus everything outside
    `records`, stay as they were."""
    if not isinstance(body, dict) or not isinstance(body.get("records"), list):
        return body
    records = [{k: _drop(v) for k, v in row.items()} if isinstance(row, dict) else _drop(row)
               for row in body["records"]]
    return {**body, "records": records}
