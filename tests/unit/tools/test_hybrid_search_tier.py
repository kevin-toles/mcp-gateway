"""
Unit tests for MCP gateway tier parameter exposure — WBS-TXS5.

The TXS5 tier parameters are all retired: quality_tier_filter by ETDI-1.0 AC-.532 (§9 OQ#119), bloom_tier_filter plus
bloom_tier_boost by ETDI §9 OQ#118 (c) (AC-ETDI-1.0.668, user 2026-12-08).

Acceptance Criteria:
- AC-TXS5.1, 5.3, 5.4, 5.6: retired (OQ#118 (c)) — test_search_tools_reject_bloom_controls.py
- AC-TXS5.2: quality_tier_filter — retired by ETDI-1.0 AC-.532 (test_quality_tier_filter_retired.py)
- AC-TXS5.5: a call naming no tier parameter produces the basic payload with no tier filter
"""

from __future__ import annotations

import json

import httpx
import pytest

from src.core.config import Settings
from src.security.output_sanitizer import OutputSanitizer
from src.tool_dispatcher import ToolDispatcher

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def dispatcher() -> ToolDispatcher:
    return ToolDispatcher(Settings())


@pytest.fixture
def sanitizer() -> OutputSanitizer:
    return OutputSanitizer()


# AC-TXS5.1 (bloom_tier_filter), AC-TXS5.3 (bloom_tier_boost) and AC-TXS5.4 (forwarding them) are retired by ETDI
# §9 OQ#118 (c) (AC-ETDI-1.0.668, user 2026-12-08): HybridSearchInput has neither field and a call carrying either is
# refused with the named unsupported_capability error — see test_search_tools_reject_bloom_controls.py.
# AC-TXS5.2 (quality_tier_filter) retired by ETDI-1.0 AC-.532 (§9 OQ#119, v0.470): see test_quality_tier_filter_retired.py.


# ─────────────────────────────────────────────────────────────────────────────
# AC-TXS5.5  Backward compatibility: omitting new params works identically
# ─────────────────────────────────────────────────────────────────────────────


class TestOmittingTierParameters:
    """AC-TXS5.5: Omitting new tier params produces backward-compatible payload."""

    @pytest.mark.asyncio
    async def test_payload_without_tier_params_does_not_include_bloom_filter(
        self,
        dispatcher: ToolDispatcher,
        sanitizer: OutputSanitizer,
    ) -> None:
        from src.tools.hybrid_search import create_handler

        captured: dict = {}

        async def mock_transport(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return httpx.Response(200, json={"results": [], "total": 0, "execution_status": "complete", "retrieval_outcome": "no_results", "alpha": 0.7, "latency_ms": 1.0})

        dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(mock_transport))
        handler = create_handler(dispatcher, sanitizer)
        await handler(query="design patterns")

        # bloom_tier_filter must NOT appear in payload when not provided
        assert "bloom_tier_filter" not in captured

    @pytest.mark.asyncio
    async def test_payload_without_tier_params_does_not_include_quality_filter(
        self,
        dispatcher: ToolDispatcher,
        sanitizer: OutputSanitizer,
    ) -> None:
        from src.tools.hybrid_search import create_handler

        captured: dict = {}

        async def mock_transport(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return httpx.Response(200, json={"results": [], "total": 0, "execution_status": "complete", "retrieval_outcome": "no_results", "alpha": 0.7, "latency_ms": 1.0})

        dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(mock_transport))
        handler = create_handler(dispatcher, sanitizer)
        await handler(query="design patterns")

        assert "quality_tier_filter" not in captured

    @pytest.mark.asyncio
    async def test_basic_payload_fields_still_present_without_tier_params(
        self,
        dispatcher: ToolDispatcher,
        sanitizer: OutputSanitizer,
    ) -> None:
        from src.tools.hybrid_search import create_handler

        captured: dict = {}

        async def mock_transport(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return httpx.Response(200, json={"results": [], "total": 0, "execution_status": "complete", "retrieval_outcome": "no_results", "alpha": 0.7, "latency_ms": 1.0})

        dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(mock_transport))
        handler = create_handler(dispatcher, sanitizer)
        await handler(query="design patterns")

        # Core fields must still be present (backward compat)
        assert "query" in captured
        assert "limit" in captured
        assert "alpha" in captured


# AC-TXS5.6 (out-of-range bloom_tier_filter values) retired with the field (§9 OQ#118 (c), AC-ETDI-1.0.668).


# ─────────────────────────────────────────────────────────────────────────────
# ETDI-1.0.1134 (AC-ETDI-1.0.306; BEH-06.04 step 5, SCE-06.04.05; v0.61):
# "mcp-gateway's `hybrid_search` tool passes them through" — the optional code_chunks facets
# `structural_types`, `tested_structural_types` (match any) and `is_test_unit`; absent fields change nothing.
# ─────────────────────────────────────────────────────────────────────────────


def _capturing(dispatcher: ToolDispatcher, captured: dict) -> None:
    async def mock_transport(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"results": [], "total": 0, "execution_status": "complete", "retrieval_outcome": "no_results", "alpha": 0.7, "latency_ms": 1.0})

    dispatcher._client = httpx.AsyncClient(transport=httpx.MockTransport(mock_transport))


class TestCodeFacetsPassThrough:
    """AC-ETDI-1.0.306: hybrid_search passes the code facets to POST /v1/search/hybrid."""

    def test_facet_fields_default_to_none(self) -> None:
        from src.models.schemas import HybridSearchInput

        m = HybridSearchInput(query="how to test an HTTP endpoint")
        assert (m.structural_types, m.tested_structural_types, m.is_test_unit) == (None, None, None)

    @pytest.mark.asyncio
    async def test_tests_of_http_endpoints_reach_the_payload(
        self, dispatcher: ToolDispatcher, sanitizer: OutputSanitizer
    ) -> None:
        """SCE-06.04.05: "how to test an HTTP endpoint" is is_test_unit true plus tested_structural_types [http_endpoint]."""
        from src.tools.hybrid_search import create_handler

        captured: dict = {}
        _capturing(dispatcher, captured)
        await create_handler(dispatcher, sanitizer)(
            query="how to test an HTTP endpoint", source="code",
            is_test_unit=True, tested_structural_types=["http_endpoint"],
        )
        assert captured["collection"] == "code"
        assert captured["is_test_unit"] is True
        assert captured["tested_structural_types"] == ["http_endpoint"]
        assert "structural_types" not in captured

    @pytest.mark.asyncio
    async def test_structural_types_reach_the_payload(
        self, dispatcher: ToolDispatcher, sanitizer: OutputSanitizer
    ) -> None:
        from src.tools.hybrid_search import create_handler

        captured: dict = {}
        _capturing(dispatcher, captured)
        await create_handler(dispatcher, sanitizer)(
            query="retry with backoff", source="code", structural_types=["retry_loop", "timeout_guard"],
        )
        assert captured["structural_types"] == ["retry_loop", "timeout_guard"]

    @pytest.mark.asyncio
    async def test_is_test_unit_false_is_passed_not_dropped(
        self, dispatcher: ToolDispatcher, sanitizer: OutputSanitizer
    ) -> None:
        from src.tools.hybrid_search import create_handler

        captured: dict = {}
        _capturing(dispatcher, captured)
        await create_handler(dispatcher, sanitizer)(query="token validation", source="code", is_test_unit=False)
        assert captured["is_test_unit"] is False

    @pytest.mark.asyncio
    async def test_absent_facets_leave_the_payload_unchanged(
        self, dispatcher: ToolDispatcher, sanitizer: OutputSanitizer
    ) -> None:
        from src.tools.hybrid_search import create_handler

        captured: dict = {}
        _capturing(dispatcher, captured)
        await create_handler(dispatcher, sanitizer)(query="token validation", source="code")
        assert not {"structural_types", "tested_structural_types", "is_test_unit"} & captured.keys()


# ─────────────────────────────────────────────────────────────────────────────
# ETDI-1.0.1199 (AC-ETDI-1.0.314; BEH-06.04 step 5, v0.77): "v0.76: `subject_subdomains` (match any on the
# payload's `subject.subdomain`) finds tests by the code they test" — carried by "the hybrid route's
# `subject_subdomains` filter plus the mcp-gateway passthrough".
# ─────────────────────────────────────────────────────────────────────────────


class TestSubjectSubdomainsPassThrough:
    """AC-ETDI-1.0.314: hybrid_search passes subject_subdomains to POST /v1/search/hybrid."""

    def test_subject_subdomains_defaults_to_none(self) -> None:
        from src.models.schemas import HybridSearchInput

        assert HybridSearchInput(query="tests of the file system").subject_subdomains is None

    @pytest.mark.asyncio
    async def test_tests_of_filesystem_code_reach_the_payload(
        self, dispatcher: ToolDispatcher, sanitizer: OutputSanitizer
    ) -> None:
        """xv6 usertests.c:fourfiles — subject {kernel-systems-programming-operating-systems, filesystems-implementation}."""
        from src.tools.hybrid_search import create_handler

        captured: dict = {}
        _capturing(dispatcher, captured)
        await create_handler(dispatcher, sanitizer)(
            query="tests of the file system", source="code",
            is_test_unit=True, subject_subdomains=["filesystems-implementation"],
        )
        assert captured["collection"] == "code"
        assert captured["subject_subdomains"] == ["filesystems-implementation"]
        assert captured["is_test_unit"] is True

    @pytest.mark.asyncio
    async def test_an_empty_list_is_forwarded_as_given(
        self, dispatcher: ToolDispatcher, sanitizer: OutputSanitizer
    ) -> None:
        """USS-RS treats an empty list as absent (v0.66); the gateway forwards what it was given."""
        from src.tools.hybrid_search import create_handler

        captured: dict = {}
        _capturing(dispatcher, captured)
        await create_handler(dispatcher, sanitizer)(query="file system", source="code", subject_subdomains=[])
        assert captured["subject_subdomains"] == []

    @pytest.mark.asyncio
    async def test_absent_subject_subdomains_leaves_the_payload_unchanged(
        self, dispatcher: ToolDispatcher, sanitizer: OutputSanitizer
    ) -> None:
        from src.tools.hybrid_search import create_handler

        captured: dict = {}
        _capturing(dispatcher, captured)
        await create_handler(dispatcher, sanitizer)(query="file system", source="code")
        assert "subject_subdomains" not in captured


# ─────────────────────────────────────────────────────────────────────────────
# ETDI-1.0.1231 (AC-ETDI-1.0.318) and .1239 (AC-ETDI-1.0.319); BEH-06.04 step 5, v0.82: "`subject_domains` (match any
# on `subject.domain`) also finds a test whose subject is set at domain level only …, and `frameworks` (match any on
# the payload's `frameworks`) finds units by framework; mcp-gateway's `hybrid_search` passes both through".
# ─────────────────────────────────────────────────────────────────────────────


class TestSubjectDomainsAndFrameworksPassThrough:
    """AC-ETDI-1.0.318 / .319: hybrid_search passes subject_domains and frameworks only when set."""

    def test_both_default_to_none(self) -> None:
        from src.models.schemas import HybridSearchInput

        m = HybridSearchInput(query="Flask tests")
        assert (m.subject_domains, m.frameworks) == (None, None)

    @pytest.mark.asyncio
    async def test_subject_domains_reaches_the_payload(
        self, dispatcher: ToolDispatcher, sanitizer: OutputSanitizer
    ) -> None:
        """SCE-06.04.09: subject_domains [web-development] finds P (domain-level subject) and Q."""
        from src.tools.hybrid_search import create_handler

        captured: dict = {}
        _capturing(dispatcher, captured)
        await create_handler(dispatcher, sanitizer)(
            query="Flask tests", source="code", is_test_unit=True, subject_domains=["web-development"],
        )
        assert captured["subject_domains"] == ["web-development"]
        assert "frameworks" not in captured

    @pytest.mark.asyncio
    async def test_frameworks_reaches_the_payload(
        self, dispatcher: ToolDispatcher, sanitizer: OutputSanitizer
    ) -> None:
        """SCE-06.04.08: the query "Flask tests" as frameworks [flask]."""
        from src.tools.hybrid_search import create_handler

        captured: dict = {}
        _capturing(dispatcher, captured)
        await create_handler(dispatcher, sanitizer)(query="Flask tests", source="code", frameworks=["flask"])
        assert captured["frameworks"] == ["flask"]
        assert "subject_domains" not in captured

    @pytest.mark.asyncio
    async def test_absent_fields_leave_the_payload_unchanged(
        self, dispatcher: ToolDispatcher, sanitizer: OutputSanitizer
    ) -> None:
        from src.tools.hybrid_search import create_handler

        captured: dict = {}
        _capturing(dispatcher, captured)
        await create_handler(dispatcher, sanitizer)(query="Flask tests", source="code")
        assert not {"subject_domains", "frameworks"} & captured.keys()
