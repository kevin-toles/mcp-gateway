"""FastMCP server — WBS-MCP8 (GREEN).

Creates a FastMCP server instance with all 6 platform tools registered
from the ``ToolRegistry``.  Each tool handler validates input via its
Pydantic model, dispatches to the appropriate backend service, and
sanitizes the output before returning.

Reference: AC-8.1 (SSE/HTTP transport), AC-8.2 (tools/list),
           AC-8.3 (tools/call pipeline), AC-8.4 (registry-driven)
"""

from collections.abc import Callable
from typing import Any

from fastmcp import FastMCP

from src.security.output_sanitizer import OutputSanitizer
from src.security.tool_errors import HANDLER_TOOLS
from src.tool_dispatcher import ToolDispatcher
from src.tool_registry import ToolRegistry
from src.tools import (
    a2a_cancel_task,
    a2a_get_task,
    a2a_send_message,
    analyze_taxonomy_coverage,
    ask,
    audit_code_metrics,
    audit_codebase_scan,
    audit_corpus_search,
    audit_dependency_assess,
    audit_quality_scan,
    audit_resolve_lookup,
    audit_search_cves,
    audit_search_exploits,
    audit_security_scan,
    batch_enrich_metadata,
    batch_extract_metadata,
    cms_chunk,
    cms_get_glossary,
    cms_get_metrics,
    cms_glossary_define,
    cms_optimize,
    cms_process,
    cms_validate,
    cms_warmup,
    code_analyze,
    code_pattern_audit,
    convert_pdf_to_json,
    convert_youtube_to_json,
    diagram_search,
    enhance_guideline,
    enrich_book_metadata,
    extract_book_metadata,
    find_code_pattern,
    generate_taxonomy,
    graph_query,
    graph_traverse,
    hybrid_search,
    inference_tool,
    knowledge_refine,
    knowledge_search,
    llm_complete,
    pattern_search,
    push_to_github,
    rename_normalization,
    sa_architecture_mapping_log,
    sa_batch_scan,
    sa_build_call_graph,
    sa_detect_boundaries,
    sa_detect_dead_code,
    sa_detect_drift,
    sa_detect_events,
    sa_detect_messaging,
    sa_detect_patterns,
    sa_evaluate_fitness,
    sa_extract_architecture,
    sa_get_fitness_functions,
    sa_platform_scan,
    search_in,
    semantic_search,
    uss_embed,
    uss_fitness_batch,
    uss_fitness_evaluate,
    uss_graph_query,
    uss_graph_traverse,
    uss_hydrate,
    uss_ring_search,
    validate_design_doc,
    validate_wbs,
    sdlc_execute,
)

# ── Handler factory mapping ────────────────────────────────────────────

_HANDLER_FACTORIES: dict[str, Callable[..., Any]] = {
    "semantic_search": semantic_search.create_handler,
    "hybrid_search": hybrid_search.create_handler,
    "graph_traverse": graph_traverse.create_handler,
    # Issue #6: consolidated KB tools
    "knowledge_search": knowledge_search.create_handler,
    "knowledge_refine": knowledge_refine.create_handler,
    "pattern_search": pattern_search.create_handler,
    # diagram_search: semantic search over ascii_diagrams via CLIP cross-modal encoding
    "diagram_search": diagram_search.create_handler,
    "code_analyze": code_analyze.create_handler,
    "code_pattern_audit": code_pattern_audit.create_handler,
    "graph_query": graph_query.create_handler,
    "llm_complete": llm_complete.create_handler,
    "a2a_send_message": a2a_send_message.create_handler,
    "a2a_get_task": a2a_get_task.create_handler,
    "a2a_cancel_task": a2a_cancel_task.create_handler,
    # Workflow tools (WBS-WF6)
    "convert_pdf": convert_pdf_to_json.create_handler,
    "convert_youtube": convert_youtube_to_json.create_handler,
    "extract_book_metadata": extract_book_metadata.create_handler,
    "batch_extract_metadata": batch_extract_metadata.create_handler,
    "generate_taxonomy": generate_taxonomy.create_handler,
    "enrich_book_metadata": enrich_book_metadata.create_handler,
    "batch_enrich_metadata": batch_enrich_metadata.create_handler,
    "push_to_github": push_to_github.create_handler,
    "enhance_guideline": enhance_guideline.create_handler,
    # Taxonomy Analysis (WBS-TAP9)
    "analyze_taxonomy_coverage": analyze_taxonomy_coverage.create_handler,
    # Audit Service tools (WBS-AEI13)
    "audit_security_scan": audit_security_scan.create_handler,
    "audit_code_metrics": audit_code_metrics.create_handler,
    "audit_corpus_search": audit_corpus_search.create_handler,
    # AEI-18: Dependency assessment
    "audit_dependency_assess": audit_dependency_assess.create_handler,
    # AEI-20: Resolution lookup
    "audit_resolve_lookup": audit_resolve_lookup.create_handler,
    # AEI-23: VRE quarantine tools
    "audit_search_exploits": audit_search_exploits.create_handler,
    "audit_search_cves": audit_search_cves.create_handler,
    "audit_quality_scan": audit_quality_scan.create_handler,
    # MCP Facade tools (MCP-F)
    "ask": ask.create_handler,
    "search_in": search_in.create_handler,
    "find_code_pattern": find_code_pattern.create_handler,
    # WBS-RN: Rename normalization
    "rename_normalization": rename_normalization.create_handler,
    # Audit full codebase scan (VRE-SCAN)
    "audit_codebase_scan": audit_codebase_scan.create_handler,
    # Inference (inference-service-cpp :8085)
    "inference": inference_tool.create_handler,
    # ── Struct-Analyzer (Go :8088) — sa_* tools ────────────────────────
    "sa_detect_patterns": sa_detect_patterns.create_handler,
    "sa_detect_boundaries": sa_detect_boundaries.create_handler,
    "sa_detect_events": sa_detect_events.create_handler,
    "sa_detect_messaging": sa_detect_messaging.create_handler,
    "sa_build_call_graph": sa_build_call_graph.create_handler,
    "sa_detect_dead_code": sa_detect_dead_code.create_handler,
    "sa_extract_architecture": sa_extract_architecture.create_handler,
    "sa_detect_drift": sa_detect_drift.create_handler,
    "sa_architecture_mapping_log": sa_architecture_mapping_log.create_handler,
    "sa_platform_scan": sa_platform_scan.create_handler,
    "sa_batch_scan": sa_batch_scan.create_handler,
    "sa_evaluate_fitness": sa_evaluate_fitness.create_handler,
    "sa_get_fitness_functions": sa_get_fitness_functions.create_handler,
    # ── Context Management Service (CMS :8086) ─────────────────────────
    "cms_warmup": cms_warmup.create_handler,
    "cms_validate": cms_validate.create_handler,
    "cms_chunk": cms_chunk.create_handler,
    "cms_optimize": cms_optimize.create_handler,
    "cms_process": cms_process.create_handler,
    "cms_get_metrics": cms_get_metrics.create_handler,
    "cms_glossary_define": cms_glossary_define.create_handler,
    "cms_get_glossary": cms_get_glossary.create_handler,
    # ── Pending: unified-search-rs (Rust :8089) ────────────────────────
    "uss_ring_search": uss_ring_search.create_handler,
    "uss_embed": uss_embed.create_handler,
    "uss_hydrate": uss_hydrate.create_handler,
    "uss_fitness_evaluate": uss_fitness_evaluate.create_handler,
    "uss_fitness_batch": uss_fitness_batch.create_handler,
    "uss_graph_query": uss_graph_query.create_handler,
    "uss_graph_traverse": uss_graph_traverse.create_handler,
    # Validation Service (ASCP.VS7)
    "validate_wbs": validate_wbs.create_handler,
    "validate_design_doc": validate_design_doc.create_handler,
    # SDLC Execution (ASCP.INT.3 / CAP-01)
    "sdlc_execute": sdlc_execute.create_handler,
}


# ── Server factory ─────────────────────────────────────────────────────


class _ErrorStatusDispatcher:
    """The real dispatcher for the Admin MCP server's non-handler tools (AC-ETDI-1.0.714, BEH-11.11 step 8 "a correct
    is_error"): a backend answer with an error status raises BackendErrorResult carrying the status plus the sanitized
    body, so the call fails instead of returning the error as a normal result. Everything else passes through. The
    REST tools route does not use it: it answers the backend's own status (AC-ETDI-1.0.465)."""

    def __init__(self, dispatcher: Any, sanitizer: OutputSanitizer) -> None:
        self._dispatcher = dispatcher
        self._sanitizer = sanitizer

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dispatcher, name)

    async def dispatch(self, *args: Any, **kwargs: Any) -> Any:
        from src.core.errors import BackendErrorResult

        result = await self._dispatcher.dispatch(*args, **kwargs)
        status = getattr(result, "status_code", 200)
        if isinstance(status, int) and status >= 400:
            raise BackendErrorResult(status, self._sanitizer.sanitize(result.body))
        return result


def create_mcp_server(
    registry: ToolRegistry,
    dispatcher: ToolDispatcher,
    sanitizer: OutputSanitizer,
) -> FastMCP:
    """Create a FastMCP server with all tools from the registry.

    Each tool is registered with its YAML-defined description and a
    handler that performs: validate → dispatch → sanitize → return.

    Args:
        registry:   Loaded ``ToolRegistry`` (from YAML config).
        dispatcher: ``ToolDispatcher`` for backend HTTP calls.
        sanitizer:  ``OutputSanitizer`` (passthrough in Phase 1).

    Returns:
        A configured ``FastMCP`` instance ready for SSE/HTTP transport.
    """
    from src.security.tool_errors import validation_error_middleware

    mcp = FastMCP(
        name="mcp-gateway",
    )
    mcp.add_middleware(validation_error_middleware())   # AC-ETDI-1.0.448

    for tool_def in registry.list_all():
        factory = _HANDLER_FACTORIES.get(tool_def.name)
        if factory is None:
            raise ValueError(
                f"No handler factory for tool '{tool_def.name}'. Available: {sorted(_HANDLER_FACTORIES.keys())}"
            )
        # AC-ETDI-1.0.714: a non-handler tool's backend error fails the MCP call (is_error) with the body kept. The 13
        # handler tools judge their own USS-RS results (tool_errors.checked).
        tool_dispatcher = dispatcher if tool_def.name in HANDLER_TOOLS else _ErrorStatusDispatcher(dispatcher, sanitizer)
        handler = factory(tool_dispatcher, sanitizer)
        mcp.tool(
            name=tool_def.name,
            description=tool_def.description,
        )(handler)

    return mcp
