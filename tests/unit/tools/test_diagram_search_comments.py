"""ETDI-1.0.1609 (AC-ETDI-1.0.390, §9 OQ#82 (B), v0.216): diagram_search's comments name the route it uses —
USS-RS /v1/search/hybrid with collection ascii_diagrams, encoded with the COS embedding profile (BEH-08.03 step 2:
CLIP on image routes only, and /v1/image retires) — and no longer claim a CLIP 512-dim encoder."""

from pathlib import Path

SRC = Path(__file__).resolve().parents[3] / "src"


def _diagram_search_dispatch_comment() -> str:
    text = (SRC / "tool_dispatcher.py").read_text()
    route = text.index('"diagram_search": DispatchRoute(')
    return text[text.rfind("\n\n", 0, route):route]


def test_the_dispatcher_comment_names_the_hybrid_route_not_clip():
    comment = _diagram_search_dispatch_comment()
    assert "CLIP" not in comment, comment
    assert "/v1/search/hybrid" in comment and "ascii_diagrams" in comment, comment


def test_the_diagram_search_tool_claims_no_clip_encoder():
    text = (SRC / "tools" / "diagram_search.py").read_text()
    assert "CLIP" not in text and "512" not in text, [l for l in text.splitlines() if "CLIP" in l or "512" in l]
    assert "/v1/search/hybrid" in text and "ascii_diagrams" in text
