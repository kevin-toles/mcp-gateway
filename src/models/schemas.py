"""Tool input/output Pydantic models — WBS-MCP1.6, MCP4 (GREEN).

Shared response models and all 9 tool input schemas with field-level
constraints, null-byte stripping, and Unicode NFC normalization.

Reference: Strategy §4.3 (Input Validation), §8 APP_SEC.API_SECURITY.INPUT_VALIDATION
"""
_DESC_MAX_RESULTS = "Max results (canonical)"
_DESC_MAX_ALIAS = "Max results (alias for top_k)"
_DESC_MAX_ALIAS_LIMIT = "Max results (alias for limit)"
_ERR_TOPK_LIMIT = "Cannot specify both top_k and limit with different values"

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from src.security.cypher_validator import CypherValidationError, validate_cypher
from src.security.input_validators import sanitize_string


class SearchStatus(BaseModel):
    """The two required top-level words of every search response (ETDI OQ#94, AC-ETDI-1.0.495, v0.366). They are the
    only visible status: which collection failed stays internal (CANON)."""

    execution_status: Literal["complete", "partial"]
    retrieval_outcome: Literal["results", "no_results"]


def _refuse_expansion(value: bool) -> bool:
    """Taxonomy query expansion is retired (ETDI OQ#81, AC-ETDI-1.0.496): a request for it is refused with a clear
    error, never silently ignored. USS-RS rejects the field, so the gateway never forwards it."""
    if value:
        raise ValueError("expand_taxonomy is retired: taxonomy query expansion is no longer available")
    return value


def _refuse_retired_search_controls(data: Any) -> Any:
    """The difficulty and Bloom-tier search controls are retired (ETDI §9 OQ#118 (c), AC-ETDI-1.0.668): input carrying
    one, any value, is refused with the named unsupported_capability error — the same error the MCP and REST entry
    points answer — never silently ignored. Not a ValueError, so pydantic lets it through unchanged."""
    from src.security.tool_errors import RETIRED_SEARCH_CONTROLS, unsupported_capability

    if isinstance(data, dict):
        for parameter in RETIRED_SEARCH_CONTROLS:
            if parameter in data:
                raise unsupported_capability(parameter)
    return data


class HealthResponse(BaseModel):
    """Response model for GET /health."""

    service: str
    version: str
    dependencies: dict[str, str] = Field(default_factory=dict)
    status: str
    uptime_seconds: float


# ── Shared sanitization validator ───────────────────────────────────────


def _sanitize_str_field(v: str) -> str:
    """Pydantic field_validator wrapper around sanitize_string."""
    if isinstance(v, str):
        return sanitize_string(v)
    return v


# ── Tool input schemas (AC-4.6: all 9) ─────────────────────────────────


class SemanticSearchInput(BaseModel):
    """Input for semantic_search tool.

    **Parameter compatibility:** Accepts BOTH `top_k` and `limit` interchangeably
    to prevent LLM validation errors. Canonical form is `top_k`.
    """

    query: str = Field(..., min_length=1, max_length=2000)
    collection: str = Field(default="all", pattern=r"^(code|docs|textbooks|chapters|all)$")
    top_k: int | None = Field(default=None, ge=1, le=100, description=_DESC_MAX_RESULTS)
    limit: int | None = Field(default=None, ge=1, le=100, description=_DESC_MAX_ALIAS)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("query", mode="before")
    @classmethod
    def sanitize_query(cls, v: str) -> str:
        return _sanitize_str_field(v)

    @model_validator(mode="after")
    def normalize_result_count(self) -> "SemanticSearchInput":
        """Accept top_k OR limit, normalize to top_k (canonical form)."""
        if self.top_k is None and self.limit is None:
            self.top_k = 10  # default
        elif self.top_k is None:
            self.top_k = self.limit  # normalize limit → top_k
        elif self.limit is not None and self.limit != self.top_k:
            raise ValueError(_ERR_TOPK_LIMIT)
        self.limit = None  # clear alias
        return self


class HybridSearchInput(BaseModel):
    """Input for hybrid_search tool — WBS-TXS5 (tier params added).

    **Parameter compatibility:** Accepts BOTH `top_k` and `limit` interchangeably
    to prevent LLM validation errors. Canonical form is `top_k`.
    """

    query: str = Field(..., min_length=1, max_length=2000)
    collection: str = Field(default="all", pattern=r"^(code|docs|textbooks|chapters|all)$")
    top_k: int | None = Field(default=None, ge=1, le=100, description=_DESC_MAX_RESULTS)
    limit: int | None = Field(default=None, ge=1, le=100, description=_DESC_MAX_ALIAS)
    semantic_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    keyword_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    # TXS5 tier parameters retired: quality_tier_filter (AC-ETDI-1.0.532, §9 OQ#119, v0.470), refused by
    # refuse_quality_tier_filter; bloom_tier_filter plus bloom_tier_boost (AC-ETDI-1.0.668, §9 OQ#118 (c), v0.657),
    # refused by refuse_retired_search_controls with the named unsupported_capability error
    _retired_controls = model_validator(mode="before")(lambda cls, data: _refuse_retired_search_controls(data))
    # ── Graph control ──────────────────────────────────────────────────────
    include_graph: bool = Field(
        default=True,
        description="Include Neo4j graph-based scoring in result fusion (set False for pure vector search)",
    )
    # ── MMR reranking (score/MMR traversal style) ──────────────────────────
    mmr_rerank: bool = Field(
        default=False,
        description="Apply Maximal Marginal Relevance (MMR) reranking for diversity (score/MMR traversal)",
    )
    mmr_lambda: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="MMR lambda: 0.0=maximum diversity, 1.0=maximum relevance (only used when mmr_rerank=True)",
    )
    # ── Taxonomy query expansion: retired (ETDI OQ#81, AC-ETDI-1.0.496) ────
    expand_taxonomy: bool = Field(
        default=False,
        description="Retired: taxonomy query expansion is no longer available; true is refused",
    )

    _retired_expansion = field_validator("expand_taxonomy")(lambda cls, v: _refuse_expansion(v))
    # ── Custom traversal / domain focus ───────────────────────────────────
    focus_areas: list[str] | None = Field(
        default=None,
        description="Domain focus areas for relevance scoring (e.g. ['llm_rag', 'microservices_architecture'])",
    )
    focus_keywords: list[str] | None = Field(
        default=None,
        description="Custom keywords to boost relevance scoring in result fusion",
    )
    # ── Code facets (ETDI v0.61 BEH-06.04 step 5) — code_chunks only ─────
    structural_types: list[str] | None = Field(
        default=None,
        description="Code units whose structural types include any of these (e.g. ['http_endpoint', 'retry_loop'])",
    )
    tested_structural_types: list[str] | None = Field(
        default=None,
        description="Test units linked to code of any of these structural types (e.g. ['http_endpoint'])",
    )
    is_test_unit: bool | None = Field(
        default=None,
        description="True for test code only, False for non-test code only",
    )
    subject_subdomains: list[str] | None = Field(
        default=None,
        description="Test units whose subject (the code they test) is in any of these subdomains "
        "(e.g. ['filesystems-implementation']) (ETDI v0.76)",
    )
    subject_domains: list[str] | None = Field(
        default=None,
        description="Test units whose subject is in any of these domains, including subjects set at domain level "
        "only (e.g. ['web-development']) (ETDI v0.82)",
    )
    frameworks: list[str] | None = Field(
        default=None,
        description="Code units wired to any of these frameworks (e.g. ['flask']) (ETDI v0.82)",
    )

    @field_validator("query", mode="before")
    @classmethod
    def sanitize_query(cls, v: str) -> str:
        return _sanitize_str_field(v)

    @model_validator(mode="before")
    @classmethod
    def refuse_quality_tier_filter(cls, data: Any) -> Any:
        """quality_tier_filter is retired (AC-ETDI-1.0.532, §9 OQ#119): a call still carrying it is refused naming it."""
        if isinstance(data, dict) and "quality_tier_filter" in data:
            raise ValueError("quality_tier_filter is no longer supported; remove it")
        return data

    @model_validator(mode="after")
    def normalize_result_count(self) -> "HybridSearchInput":
        """Accept top_k OR limit, normalize to top_k (canonical form)."""
        if self.top_k is None and self.limit is None:
            self.top_k = 10  # default
        elif self.top_k is None:
            self.top_k = self.limit  # normalize limit → top_k
        elif self.limit is not None and self.limit != self.top_k:
            raise ValueError(_ERR_TOPK_LIMIT)
        self.limit = None  # clear alias
        return self


class GraphTraverseInput(BaseModel):
    """Input for graph_traverse tool — breadth-first traversal from one start node (USS-RS /v1/graph/traverse)."""

    start_nodes: list[str] = Field(
        ...,
        min_length=1,
        description="Starting Neo4j node IDs for BFS graph traversal",
    )
    relationship_types: list[str] | None = Field(
        default=None,
        description="Relationship types to follow (e.g. ['SIMILAR_TO', 'PREREQUISITE_OF_CHAPTER']); None = all types",
    )
    max_depth: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum BFS traversal depth",
    )
    limit: int = Field(
        default=50,
        ge=1,
        le=500,
        description="Maximum number of nodes to return",
    )

    @field_validator("start_nodes", mode="before")
    @classmethod
    def sanitize_start_nodes(cls, v: list[str]) -> list[str]:
        return [sanitize_string(n) if isinstance(n, str) else n for n in v]


class CodeAnalyzeInput(BaseModel):
    """Input for code_analyze tool."""

    code: str = Field(..., min_length=1, max_length=100000)
    language: str = Field(default="", max_length=20)
    analysis_type: str = Field(
        default="all",
        pattern=r"^(complexity|dependencies|patterns|quality|security|all)$",
    )

    @field_validator("code", mode="before")
    @classmethod
    def sanitize_code(cls, v: str) -> str:
        return _sanitize_str_field(v)


class CodePatternAuditInput(BaseModel):
    """Input for code_pattern_audit tool."""

    code: str = Field(..., min_length=1, max_length=100000)
    language: str = Field(default="", max_length=20)
    confidence_threshold: float = Field(default=0.3, ge=0.0, le=1.0)

    @field_validator("code", mode="before")
    @classmethod
    def sanitize_code(cls, v: str) -> str:
        return _sanitize_str_field(v)


class GraphQueryInput(BaseModel):
    """Input for graph_query tool."""

    cypher: str = Field(..., max_length=5000)
    parameters: dict = Field(default_factory=dict)

    @field_validator("cypher", mode="before")
    @classmethod
    def validate_cypher_field(cls, v: str) -> str:
        """Reject write operations and admin commands (AC-5.6 / MCP5.16)."""
        if isinstance(v, str):
            try:
                validate_cypher(v)
            except CypherValidationError as exc:
                raise ValueError(str(exc)) from exc
        return v


class LLMCompleteInput(BaseModel):
    """Input for llm_complete tool."""

    prompt: str = Field(..., min_length=1, max_length=50000)
    system_prompt: str = Field(default="", max_length=10000)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=1, le=32768)
    model_preference: str = Field(default="auto", pattern=r"^(auto|local|cloud)$")

    @field_validator("prompt", "system_prompt", mode="before")
    @classmethod
    def sanitize_prompts(cls, v: str) -> str:
        return _sanitize_str_field(v)


# Agent tool schemas (RunDiscussionInput, RunAgentFunctionInput,
# AgentExecuteInput) removed 2026-02-08: ai-agents is not in the
# MCP tool path. MCP tools dispatch direct to backend services.


# ── A2A Protocol tool schemas (MCP ↔ A2A bridge) ───────────────────────


class A2ASendMessageInput(BaseModel):
    """Input for a2a_send_message tool — create a task via A2A protocol."""

    content: str = Field(..., min_length=1, max_length=50000, description="Message content to send to the agent")
    skill_id: str = Field(default="", max_length=100, description="Target skill/function ID (optional)")
    context_id: str = Field(default="", max_length=100, description="Context ID for task grouping (optional)")

    @field_validator("content", mode="before")
    @classmethod
    def sanitize_content(cls, v: str) -> str:
        return _sanitize_str_field(v)


class A2AGetTaskInput(BaseModel):
    """Input for a2a_get_task tool — retrieve task status and results."""

    task_id: str = Field(..., min_length=1, max_length=100, description="The A2A task ID to retrieve")


class A2ACancelTaskInput(BaseModel):
    """Input for a2a_cancel_task tool — cancel a running task."""

    task_id: str = Field(..., min_length=1, max_length=100, description="The A2A task ID to cancel")


# ── Workflow tool schemas (WBS-WF6) ─────────────────────────────────────


class ConvertPDFInput(BaseModel):
    """Input for convert_pdf tool — convert PDF to structured JSON."""

    input_path: str = Field(..., min_length=1, max_length=1000, description="Path to PDF file or directory of PDFs")
    output_path: str | None = Field(
        default=None, max_length=1000, description="Output JSON path (single) or directory (batch). Auto-generated if omitted."
    )
    file_pattern: str = Field(default="*.pdf", description="Glob pattern when input_path is a directory (default: *.pdf)")
    skip_existing: bool = Field(default=True, description="Skip PDFs that already have a JSON output file")
    enable_ocr: bool = Field(default=True, description="Enable OCR fallback for image-only pages")
    workers: int = Field(default=6, ge=1, le=16, description="Concurrent conversions (default: 6, max: 16)")

    @field_validator("input_path", mode="before")
    @classmethod
    def sanitize_input_path(cls, v: str) -> str:
        return _sanitize_str_field(v)


# Backwards-compatible alias — kept until all callers migrate to ConvertPDFInput
ConvertPDFToJsonInput = ConvertPDFInput


class ConvertYouTubeInput(BaseModel):
    """Input for convert_youtube tool — convert YouTube transcript JSONs to pipeline-compatible raw JSONs."""

    input_path: str = Field(..., min_length=1, max_length=1000, description="Path to a YouTube JSON file or directory of them")
    output_path: str | None = Field(
        default=None, max_length=1000, description="Output directory. Auto-generated if omitted."
    )
    skip_existing: bool = Field(default=True, description="Skip videos that already have a converted JSON")
    workers: int = Field(default=6, ge=1, le=16, description="Concurrent conversions (default: 6, max: 16)")
    min_paragraphs: int = Field(default=3, ge=1, le=20, description="Minimum paragraphs per detected chapter segment (default: 3)")

    @field_validator("input_path", mode="before")
    @classmethod
    def sanitize_input_path(cls, v: str) -> str:
        return _sanitize_str_field(v)


class ExtractBookMetadataInput(BaseModel):
    """Input for extract_book_metadata tool — extract metadata from book JSON."""

    input_path: str = Field(..., min_length=1, max_length=1000, description="Path to book JSON file")
    output_path: str | None = Field(
        default=None, max_length=1000, description="Output path (auto-generated if omitted)"
    )
    chapters: list[dict] | None = Field(default=None, description="Pre-defined chapter definitions (skips auto-detect)")
    options: dict | None = Field(default=None, description="Metadata extraction options")

    @field_validator("input_path", mode="before")
    @classmethod
    def sanitize_input_path(cls, v: str) -> str:
        return _sanitize_str_field(v)


class BatchExtractMetadataInput(BaseModel):
    """Input for batch_extract_metadata tool — batch extraction with progress."""

    input_dir: str = Field(..., min_length=1, max_length=1000, description="Directory containing raw book JSON files")
    output_dir: str | None = Field(
        default=None, max_length=1000, description="Output directory for metadata (defaults to sibling 'metadata' dir)"
    )
    file_pattern: str = Field(
        default="*.json",
        max_length=100,
        description="Glob pattern for book files",
    )
    skip_existing: bool = Field(default=True, description="Skip books that already have metadata output files")

    @field_validator("input_dir", mode="before")
    @classmethod
    def sanitize_input_dir(cls, v: str) -> str:
        return _sanitize_str_field(v)


_VALID_TAXONOMY_DOMAINS = frozenset({"python", "architecture", "data_science", "auto"})


class GenerateTaxonomyInput(BaseModel):
    """Input for generate_taxonomy tool — build taxonomy from tiered book corpus."""

    tier_books: dict[str, list[str]] = Field(
        ...,
        description="Mapping of tier name to list of enriched book JSON paths",
    )
    output_path: str | None = Field(
        default=None, max_length=1000, description="Output taxonomy JSON path (auto-generated if omitted)"
    )
    concepts: list[str] | None = Field(default=None, description="Seed concept list (optional)")
    domain: str = Field(
        default="auto",
        description="Knowledge domain: python, architecture, data_science, auto",
    )

    @field_validator("tier_books", mode="before")
    @classmethod
    def tier_books_not_empty(cls, v: dict) -> dict:
        if not v:
            raise ValueError("tier_books must not be empty")
        return v

    @field_validator("domain", mode="before")
    @classmethod
    def validate_domain(cls, v: str) -> str:
        if v not in _VALID_TAXONOMY_DOMAINS:
            raise ValueError(f"domain must be one of {sorted(_VALID_TAXONOMY_DOMAINS)}")
        return v


class EnrichBookMetadataInput(BaseModel):
    """Input for enrich_book_metadata tool — enrich metadata via CO pipeline (DMA-§2.3)."""

    input_path: str = Field(..., min_length=1, max_length=1000, description="Path to WF1 metadata JSON file")
    output_path: str | None = Field(
        default=None, max_length=1000, description="Path to write enriched output (auto-generated if omitted)"
    )
    taxonomy_path: str | None = Field(default=None, max_length=1000, description="Path to taxonomy JSON file")
    mode: str = Field(default="msep", description="Enrichment mode (informational)")

    @field_validator("input_path", mode="before")
    @classmethod
    def sanitize_input_path(cls, v: str) -> str:
        return _sanitize_str_field(v)


class BatchEnrichMetadataInput(BaseModel):
    """Input for batch_enrich_metadata tool — batch enrich all metadata files in a directory."""

    metadata_dir: str = Field(
        default="/Users/kevintoles/POC/ai-platform-data/collections/software-engineering/metadata",
        min_length=1,
        max_length=1000,
        description="Directory containing *_metadata.json files",
    )
    output_dir: str = Field(
        default="/Users/kevintoles/POC/ai-platform-data/collections/software-engineering/enriched",
        min_length=1,
        max_length=1000,
        description="Output directory for enriched JSON files",
    )
    taxonomy_path: str | None = Field(default=None, max_length=1000, description="Path to taxonomy JSON file")
    mode: str = Field(
        default="auto",
        pattern=r"^(auto|software|foundation)$",
        description=(
            "Enrichment mode: 'auto' (detect from metadata_dir path — "
            "ext_metadata → foundation, else software), 'software' (default KB), "
            "'foundation' (scientific collections, auto-sets vtf/seed/classifier/"
            "graphcodebert unless overridden)."
        ),
    )
    vtf_path: str | None = Field(
        default=None,
        max_length=1000,
        description=(
            "Path to validated term filter JSON (overrides CO default; "
            "pass ESC_validated_term_filter.json for scientific collections)"
        ),
    )
    seed_concepts: list[str] | None = Field(
        default=None,
        description=(
            "SBERT anchor concepts for ConceptValidator "
            "(overrides SEED_PROGRAMMING_CONCEPTS; pass SEED_SCIENTIFIC_CONCEPTS "
            "for scientific collections)"
        ),
    )
    classifier_enabled: bool = Field(
        default=True, description="Enable HTC LightGBM classifier (set False for scientific collections)"
    )
    graphcodebert_enabled: bool = Field(
        default=True, description="Enable GraphCodeBERT validation (set False for scientific collections)"
    )
    raw_content_dir: str | None = Field(
        default=None,
        max_length=1000,
        description=(
            "Directory containing raw book JSONs (with 'content' per chapter). "
            "Required for foundation collections (e.g. ext_raw/<domain>/). "
            "Omit for software KB."
        ),
    )
    resume: bool = Field(default=True, description="Skip books that already have an enriched output file")
    limit: int = Field(default=0, ge=0, description="Cap at N books (0 = no limit)")
    book: str = Field(default="", max_length=500, description="Process only books whose filename contains this string")
    workers: int = Field(
        default=24,
        ge=1,
        le=64,
        description="Number of parallel enrichment workers (default 24, max 64)",
    )

    @field_validator("metadata_dir", "output_dir", mode="before")
    @classmethod
    def sanitize_dir(cls, v: str) -> str:
        return _sanitize_str_field(v)


class RenameNormalizationInput(BaseModel):
    """Input for rename_normalization tool — run the 4-round PDF rename protocol."""

    source_dir: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Directory of PDF/EPUB files to analyze",
    )
    output: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Absolute path to write rename_suggestions.json",
    )
    limit: int = Field(
        default=0,
        ge=0,
        description="Cap at N files for testing (0 = no limit)",
    )

    @field_validator("source_dir", "output", mode="before")
    @classmethod
    def sanitize_paths(cls, v: str) -> str:
        return _sanitize_str_field(v)


class PushToGithubInput(BaseModel):
    """Input for push_to_github tool — push one or more files to a GitHub repo via git push.

    Flexible input formats:
      - Single file:         files="/path/to/file.pdf"
      - Comma-separated:     files="/path/1.pdf,/path/2.pdf,/path/3.pdf"
      - Array:               files=["/path/1.pdf", "/path/2.pdf"]
      - JSON file reference: files_json="/tmp/files.json" (with files=[])

    Note: skip_existing defaults to True in backend script (--no-skip-existing disables it).
    """

    files: list[str] | str = Field(
        default_factory=list,
        description="File path(s): string (single/comma-separated), array, or [] if using files_json",
    )
    files_json: str | None = Field(
        default=None,
        description="Path to JSON file containing array of file paths (e.g. '/tmp/files.json')",
    )
    repo: str = Field(
        default="kevin-toles/pdf-text-repo",
        min_length=1,
        max_length=200,
        description="GitHub repo as owner/name",
    )
    dest: str = Field(
        default="Textbooks",
        min_length=1,
        max_length=500,
        description="Destination directory path inside the repo (e.g. 'Textbooks')",
    )

    @model_validator(mode="after")
    def normalize_and_load_files(self) -> "PushToGithubInput":
        """Normalize all input formats to a validated list of absolute file paths."""
        import json
        import os

        # 1. Normalize string → list
        if isinstance(self.files, str):
            if not self.files:
                self.files = []
            # Handle comma-separated paths (common LLM mistake)
            elif "," in self.files:
                self.files = [p.strip() for p in self.files.split(",") if p.strip()]
            else:
                self.files = [self.files]

        # 2. Load from JSON file if provided
        if self.files_json:
            if not os.path.isfile(self.files_json):
                raise ValueError(f"JSON file not found: {self.files_json}")

            with open(self.files_json) as f:
                loaded = json.load(f)

            if not isinstance(loaded, list):
                raise ValueError(f"JSON file must contain an array, got {type(loaded)}")

            self.files = loaded
            self.files_json = None  # Clear after loading

        # 3. Validate non-empty
        if not self.files:
            raise ValueError("No files provided. Use: files='/path' OR files=['p1','p2'] OR files_json='/tmp/f.json'")

        # 4. Sanitize and validate all paths
        sanitized = []
        for f in self.files:
            clean = _sanitize_str_field(f).strip()
            if not clean:
                continue
            # Expand home directory if present
            if clean.startswith("~"):
                clean = os.path.expanduser(clean)
            sanitized.append(clean)

        if not sanitized:
            raise ValueError("All file paths were empty after sanitization")

        self.files = sanitized
        return self

    @field_validator("repo", "dest", mode="before")
    @classmethod
    def sanitize_str(cls, v: str) -> str:
        return _sanitize_str_field(v)


class MirrorCREReposInput(BaseModel):
    """Input for mirror_cre_repos tool — mirror repos into the Code Reference Engine.

    Supports auto-registration: if repo_ids contains an ID not found in the registry
    AND source_url is provided, the repo is registered automatically before mirroring.
    """

    repo_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Registry IDs of repos to mirror (e.g. ['aws-lambda-power-tuning', 'openfaas']). "
            "Omit or pass [] to mirror all repos not yet present in the CRE. "
            "If an ID is not in the registry and source_url is provided, it is registered automatically."
        ),
    )
    source_url: str | None = Field(
        default=None,
        description=(
            "GitHub URL of the repo to register if the repo_id is not yet in the registry "
            "(e.g. 'https://github.com/schedmd/slurm'). Only used when repo_ids has exactly "
            "one entry that is not already registered. Ignored when all IDs are already registered."
        ),
    )
    domain: str | None = Field(
        default=None,
        description=(
            "Registry domain ID to register the new repo under (e.g. 'infrastructure', "
            "'distributed-systems'). Required when source_url is provided and the repo_id "
            "is not yet registered. If omitted, defaults to 'specialized'."
        ),
    )
    force: bool = Field(
        default=False,
        description="Re-mirror repos even if already present in the CRE. Default: skip existing.",
    )
    auto_continue: bool = Field(
        default=False,
        description="Skip failure prompts and continue automatically.",
    )
    dry_run: bool = Field(
        default=False,
        description="Preview what would be mirrored without actually triggering workflows.",
    )

    @field_validator("repo_ids", mode="before")
    @classmethod
    def sanitize_repo_ids(cls, v: list) -> list:
        return [_sanitize_str_field(r) for r in v]


class EnhanceGuidelineInput(BaseModel):
    """Input for enhance_guideline tool — LLM-powered guideline enhancement."""

    aggregate_path: str = Field(..., min_length=1, max_length=1000, description="Path to aggregate package JSON")
    guideline_path: str = Field(..., min_length=1, max_length=1000, description="Path to guideline JSON")
    output_dir: str = Field(default="output", max_length=1000, description="Output directory for enhanced markdown")
    provider: str = Field(
        default="gateway",
        pattern=r"^(gateway|anthropic|local)$",
        description="LLM provider name",
    )
    max_tokens: int = Field(default=4096, ge=256, le=32768, description="Maximum tokens per LLM call")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Sampling temperature")

    @field_validator("aggregate_path", "guideline_path", mode="before")
    @classmethod
    def sanitize_paths(cls, v: str) -> str:
        return _sanitize_str_field(v)


# ── Taxonomy Analysis tool schema (WBS-TAP9) ───────────────────────────


class AnalyzeTaxonomyCoverageInput(BaseModel):
    """Input for analyze_taxonomy_coverage tool — taxonomy coverage analysis."""

    taxonomy_path: str = Field(..., min_length=1, max_length=1000, description="Path to taxonomy JSON file")
    output_path: str | None = Field(
        default=None, max_length=1000, description="Output path for report JSON (auto-generated if omitted)"
    )
    collection: str = Field(default="all", description="Search collection to query")
    top_k: int = Field(default=10, ge=1, le=100, description="Number of results per query")
    threshold: float = Field(default=0.3, ge=0.0, le=1.0, description="Minimum similarity threshold")
    max_leaf_nodes: int = Field(
        default=500, ge=1, le=5000, description="Maximum leaf nodes before requiring subtree_root"
    )
    subtree_root: str | None = Field(
        default=None, max_length=500, description="Limit analysis to a subtree rooted at this node"
    )
    concurrency: int = Field(default=10, ge=1, le=50, description="Max concurrent search queries")
    include_evidence: bool = Field(default=True, description="Include search evidence in report")
    scoring_weights: dict[str, float] | None = Field(
        default=None, description="Custom scoring weights {breadth, depth, spread}"
    )

    @field_validator("taxonomy_path", mode="before")
    @classmethod
    def sanitize_taxonomy_path(cls, v: str) -> str:
        return _sanitize_str_field(v)


# ── Audit Service schemas (WBS-AEI13) ──────────────────────────────────────


class AuditSecurityScanInput(BaseModel):
    """Input for audit_security_scan — scan source code for security vulnerabilities."""

    code: str = Field(..., description="Source code to scan")
    language: str = Field(default="python", description="Programming language")
    mode: str = Field(default="quick", description="Scan mode: quick or full")
    domains: list[str] | None = Field(
        default=None,
        description="Optional security domains to scan (e.g. injection, secrets)",
    )
    severity_threshold: str = Field(
        default="low",
        description="Minimum severity to report: low, medium, high, critical",
    )


class AuditCodeMetricsInput(BaseModel):
    """Input for audit_code_metrics — compute per-pillar code metrics."""

    code: str = Field(..., description="Source code to analyse")
    language: str = Field(default="python", description="Programming language")
    pillars: list[str] = Field(
        default_factory=lambda: ["structural", "architectural", "eloquence"],
        description="Pillars to compute: structural, architectural, eloquence",
    )


class AuditCorpusSearchInput(BaseModel):
    """Input for audit_corpus_search — search code corpus via Qdrant.

    **Parameter compatibility:** Accepts BOTH `top_k` and `limit` interchangeably
    to prevent LLM validation errors. Canonical form is `top_k`.
    """

    query: str = Field(..., description="Search query text")
    collections: list[str] = Field(
        default_factory=lambda: ["code_chunks", "chapters"],
        description="Qdrant collections to search",
    )
    top_k: int | None = Field(default=None, ge=1, le=100, description=_DESC_MAX_RESULTS)
    limit: int | None = Field(default=None, ge=1, le=100, description=_DESC_MAX_ALIAS)
    threshold: float = Field(default=0.7, ge=0.0, le=1.0, description="Minimum similarity score")

    @model_validator(mode="after")
    def normalize_result_count(self) -> "AuditCorpusSearchInput":
        """Accept top_k OR limit, normalize to top_k (canonical form)."""
        if self.top_k is None and self.limit is None:
            self.top_k = 10  # default
        elif self.top_k is None:
            self.top_k = self.limit  # normalize limit → top_k
        elif self.limit is not None and self.limit != self.top_k:
            raise ValueError(_ERR_TOPK_LIMIT)
        self.limit = None  # clear alias
        return self


# -- Dependency Assessment (AEI-18) ----------------------------------------


class AuditDependencyAssessInput(BaseModel):
    """Input for audit_dependency_assess -- assess declared dependency health.

    Scans the project at *source_path*, parses the manifest, and computes
    Martin instability, import ratio, and dependency weight per package.
    Returns a health score, zone classification, and violation list.
    """

    source_path: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Absolute path to the Python source directory to scan for imports.",
    )
    manifest_path: str | None = Field(
        default=None,
        description=(
            "Absolute path to pyproject.toml or requirements.txt. If omitted the tool auto-detects from source_path."
        ),
    )
    include_transitive: bool = Field(
        default=True,
        description=(
            "Whether to include transitive dependency counting via pip show. "
            "Set False to skip transitive BFS for faster scans."
        ),
    )


# -- Codebase Scanner (VRE-SCAN) ----------------------------------------


from typing import Literal


PriorityLevel = Literal["CRITICAL", "HIGH", "MEDIUM"]


class AuditCodebaseScanInput(BaseModel):
    """Input for audit_codebase_scan — walk a local codebase and return findings.

    Walks *source_path* recursively, runs the full 4-layer detection pipeline
    on each scannable file, deduplicates by (pattern_id, file), and enriches
    any SEC* findings with VRE exploit evidence and advisory context from
    Qdrant :6336.

    Scannable files: 20 tree-sitter languages (Python, Go, Java, JavaScript,
    TypeScript, C#, Rust, Kotlin, Scala, Ruby, C, C++, Elixir, PHP, Groovy,
    Objective-C, Lua, Zig, Haskell, OCaml) get language-specific tree-sitter
    rules plus language-agnostic regex SEC rules; shell (.sh .bash .zsh .fish)
    and Swift (.swift) get the regex SEC rules only. Every scanned file is also
    checked against the VRE vulnerability corpus by embedding similarity.

    Note:
        ``confidence_threshold`` and ``max_findings`` are deliberately omitted
        from the LLM-facing tool definition. These are quality/performance knobs
        that the dev team hardcodes on the backend to ensure deterministic,
        vetted results. The LLM only selects the scan target and an optional
        priority filter.
    """

    source_path: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Absolute path to the local directory (or file) to scan.",
    )
    priority_filter: list[PriorityLevel] | None = Field(
        default=None,
        description=(
            "Filter results by priority level: CRITICAL, HIGH, or MEDIUM. "
            "None = all priorities (default). "
            "CRITICAL = security with >=0.80 confidence. "
            "HIGH = security at any confidence or anti-pattern >=0.80. "
            "MEDIUM = anti-pattern any confidence, SA>=0.70, CP>=0.80."
        ),
    )


# -- Resolution Lookup (AEI-20) ----------------------------------------


class AuditResolveLookupInput(BaseModel):
    """Input for audit_resolve_lookup — look up resolution evidence chain.

    Searches the resolution knowledge base (Qdrant :6335) to return the full
    evidence chain: violation → principle → resolution pattern → code examples.
    """

    violation_type: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description=(
            "Violation type identifier or description to look up. "
            "E.g. 'sql_injection', 'DEP_LOW_RATIO', 'circular_dependency'."
        ),
    )
    pillar: str | None = Field(
        default=None,
        description=("Optional pillar hint: structural, architectural, eloquence, security, or dependency."),
    )
    include_code_examples: bool = Field(
        default=True,
        description=(
            "When True (default), fetches matching code examples from the code_chunks corpus via semantic-search."
        ),
    )


# -- VRE Quarantine Tools (AEI-23) ----------------------------------------


class AuditToolBase(BaseModel):
    """Shared base for audit search tools with result-ranking controls.

    PDW3.9 REFACTOR: Extracts common ``top_k`` and ``min_similarity``
    pagination/ranking fields so VRE search schemas don't redeclare them.

    **Parameter compatibility:** Accepts BOTH `top_k` and `limit` interchangeably
    to prevent LLM validation errors. Canonical form is `top_k`.
    """

    top_k: int | None = Field(
        default=None,
        ge=1,
        le=100,
        description="Maximum number of results to return (canonical).",
    )
    limit: int | None = Field(
        default=None,
        ge=1,
        le=100,
        description="Maximum number of results to return (alias for top_k).",
    )
    min_similarity: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score threshold for returned results.",
    )

    @model_validator(mode="after")
    def normalize_result_count(self) -> "AuditToolBase":
        """Accept top_k OR limit, normalize to top_k (canonical form)."""
        if self.top_k is None and self.limit is None:
            self.top_k = 10  # default
        elif self.top_k is None:
            self.top_k = self.limit  # normalize limit → top_k
        elif self.limit is not None and self.limit != self.top_k:
            raise ValueError(_ERR_TOPK_LIMIT)
        self.limit = None  # clear alias
        return self


class AuditSearchExploitsInput(AuditToolBase):
    """Input for audit_search_exploits — search quarantine Qdrant for exploit vectors.

    Searches the vuln_exploits collection on qdrant-quarantine (:6336) using
    CodeBERT vector embeddings. Returns ranked exploit matches with CVE
    cross-references.

    **Parameter compatibility:** Inherits dual `top_k`/`limit` support from AuditToolBase.
    """

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description=(
            "Natural-language description of the vulnerability pattern to search "
            "for (e.g. 'sql injection unsanitised user input')."
        ),
    )
    cwe_ids: list[str] | None = Field(
        default=None,
        description=("Optional list of CWE IDs to restrict results (e.g. ['CWE-89', 'CWE-79'])."),
    )
    # top_k and min_similarity inherited from AuditToolBase (PDW3.9 REFACTOR)


class AuditSearchCVEsInput(BaseModel):
    """Input for audit_search_cves — query PostgreSQL for CVE records.

    **Schema bridge (MCP ↔ Backend):** The MCP tool exposes
    ``cwe_id``/``severity``/``ecosystem`` as filter fields, but the backend
    ``POST /v1/audit/cves`` expects ``cve_id`` or ``query``.  The handler
    translates MCP filter fields into a backend ``query`` string.  Both
    dialects are accepted here.
    """

    # -- MCP dialect (translated to backend "query" by handler)
    cwe_id: str | None = Field(
        default=None,
        description="Filter by CWE identifier (e.g. 'CWE-89'). Optional. Translated to backend query.",
    )
    severity: str | None = Field(
        default=None,
        description=("Filter by severity level ('critical', 'high', 'medium', 'low'). Optional. Translated to backend query."),
    )
    ecosystem: str | None = Field(
        default=None,
        description=("Filter by affected ecosystem (e.g. 'python', 'npm', 'java'). Optional. Translated to backend query."),
    )
    limit: int = Field(
        default=50,
        ge=1,
        le=500,
        description="Maximum number of CVE records to return (default 50).",
    )

    # -- Backend dialect (passed through directly)
    cve_id: str | None = Field(
        default=None,
        description="Exact CVE identifier (e.g. 'CVE-2021-44228'). Optional. Passed directly to backend.",
    )
    query: str | None = Field(
        default=None,
        description="Free-text query string. Optional. Passed directly to backend.",
    )

    @model_validator(mode="after")
    def require_at_least_one_filter(self) -> "AuditSearchCVEsInput":
        """Reject queries with no filter criteria.

        Accepts either the MCP dialect (``cwe_id``/``severity``/``ecosystem``)
        or the backend dialect (``cve_id``/``query``).
        """
        has_mcp = self.cwe_id is not None or self.severity is not None or self.ecosystem is not None
        has_backend = self.cve_id is not None or self.query is not None
        if not has_mcp and not has_backend:
            raise ValueError(
                "At least one filter is required: provide cwe_id/severity/ecosystem "
                "(MCP dialect) or cve_id/query (backend dialect)."
            )
        return self


# -- Quality Audit (Phase 7) -----------------------------------------------


class AuditQualityScanInput(BaseModel):
    """Input for audit_quality_scan — pattern compliance and anti-pattern detection.

    Runs CP001-CP011 (coding patterns), SA001-SA008 (static analysis),
    SEC001-SEC008 (security rules), and structural anti-pattern detection
    (Blob, Lava Flow, Boat Anchor, Redundant Wrapper, Premature Abstraction).
    """

    code: str = Field(..., description="Source code to audit")
    language: str = Field(
        default="python",
        description="Language hint (currently Python AST only)",
    )
    rule_categories: list[str] | None = Field(
        default=None,
        description=(
            "Restrict to specific rule categories: function_design, naming, "
            "idiom, structure, test_quality, api_design, architecture, security. "
            "Null means all categories."
        ),
    )
    severity_threshold: str = Field(
        default="info",
        description="Minimum severity to include: info | warning | error",
    )
    include_antipatterns: bool = Field(
        default=True,
        description="Run structural anti-pattern detector (Blob, Lava Flow, etc.)",
    )


# ── Three consolidated KB tools ────────────────────────────────────────────


class KnowledgeSearchInput(BaseModel):
    """Input for knowledge_search — batteries-included KB search.

    **Parameter compatibility:** Accepts BOTH `limit` and `top_k` interchangeably
    to prevent LLM validation errors. Canonical form is `limit`.
    """

    query: str = Field(..., min_length=1, max_length=2000)
    limit: int | None = Field(default=None, ge=1, le=50, description=_DESC_MAX_RESULTS)
    top_k: int | None = Field(default=None, ge=1, le=50, description=_DESC_MAX_ALIAS_LIMIT)
    expand_taxonomy: bool = Field(
        default=False,
        description="Retired: taxonomy query expansion is no longer available; true is refused",
    )

    _retired_expansion = field_validator("expand_taxonomy")(lambda cls, v: _refuse_expansion(v))
    mmr_rerank: bool = Field(
        default=False,
        description="Apply MMR diversity reranking across the fan-out results",
    )
    mmr_lambda: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="MMR lambda: 0.0=max diversity, 1.0=max relevance",
    )
    # bloom_tier_filter retired (AC-ETDI-1.0.668, §9 OQ#118 (c), v0.657): refused with unsupported_capability
    _retired_controls = model_validator(mode="before")(lambda cls, data: _refuse_retired_search_controls(data))

    @field_validator("query", mode="before")
    @classmethod
    def sanitize_query(cls, v: str) -> str:
        return _sanitize_str_field(v)

    @model_validator(mode="after")
    def normalize_result_count(self) -> "KnowledgeSearchInput":
        """Accept limit OR top_k, normalize to limit (canonical form)."""
        if self.limit is None and self.top_k is None:
            self.limit = 10  # default
        elif self.limit is None:
            self.limit = self.top_k  # normalize top_k → limit
        elif self.top_k is not None and self.top_k != self.limit:
            raise ValueError(_ERR_TOPK_LIMIT)
        self.top_k = None  # clear alias
        return self


class KnowledgeRefineInput(BaseModel):
    """Input for knowledge_refine — targeted single-collection KB search.

    **Parameter compatibility:** Accepts BOTH `limit` and `top_k` interchangeably
    to prevent LLM validation errors. Canonical form is `limit`.
    """

    query: str = Field(..., min_length=1, max_length=2000)
    collection: str = Field(
        default="chapters",
        pattern=r"^(chapters|textbooks|code_chunks|code|pattern_instances|patterns|code_good_patterns|repo_concepts|concepts)$",
        description=(
            "Collection to search: chapters/textbooks, code_chunks/code, "
            "pattern_instances/patterns, code_good_patterns, repo_concepts/concepts"
        ),
    )
    limit: int | None = Field(default=None, ge=1, le=20, description=_DESC_MAX_RESULTS)
    top_k: int | None = Field(default=None, ge=1, le=20, description=_DESC_MAX_ALIAS_LIMIT)
    # bloom_tier_filter retired (AC-ETDI-1.0.668, §9 OQ#118 (c), v0.657): refused with unsupported_capability
    _retired_controls = model_validator(mode="before")(lambda cls, data: _refuse_retired_search_controls(data))
    # quality_tier_filter retired (AC-ETDI-1.0.532, §9 OQ#119, v0.470): refused by refuse_quality_tier_filter
    mmr_rerank: bool = Field(
        default=True,
        description="Apply MMR reranking for diversity within the single collection",
    )

    @field_validator("query", mode="before")
    @classmethod
    def sanitize_query(cls, v: str) -> str:
        return _sanitize_str_field(v)

    @model_validator(mode="before")
    @classmethod
    def refuse_quality_tier_filter(cls, data: Any) -> Any:
        """quality_tier_filter is retired (AC-ETDI-1.0.532, §9 OQ#119): a call still carrying it is refused naming it."""
        if isinstance(data, dict) and "quality_tier_filter" in data:
            raise ValueError("quality_tier_filter is no longer supported; remove it")
        return data

    @model_validator(mode="after")
    def normalize_result_count(self) -> "KnowledgeRefineInput":
        """Accept limit OR top_k, normalize to limit (canonical form)."""
        if self.limit is None and self.top_k is None:
            self.limit = 5  # default
        elif self.limit is None:
            self.limit = self.top_k  # normalize top_k → limit
        elif self.top_k is not None and self.top_k != self.limit:
            raise ValueError(_ERR_TOPK_LIMIT)
        self.top_k = None  # clear alias
        return self


class PatternSearchInput(BaseModel):
    """Input for pattern_search — code pattern and anti-pattern retrieval.

    **Parameter compatibility:** Accepts BOTH `limit` and `top_k` interchangeably
    to prevent LLM validation errors. Canonical form is `limit`.
    """

    query: str = Field(..., min_length=1, max_length=2000)
    pattern_type: str = Field(
        default="all",
        pattern=r"^(good|bad|all)$",
        description=(
            "Which pattern set to search: "
            "'good' = code_good_patterns only, "
            "'bad' = pattern_instances only, "
            "'all' = both (fan-out across all primary collections)"
        ),
    )
    limit: int | None = Field(default=None, ge=1, le=30, description=_DESC_MAX_RESULTS)
    top_k: int | None = Field(default=None, ge=1, le=30, description=_DESC_MAX_ALIAS_LIMIT)

    @field_validator("query", mode="before")
    @classmethod
    def sanitize_query(cls, v: str) -> str:
        return _sanitize_str_field(v)

    @model_validator(mode="after")
    def normalize_result_count(self) -> "PatternSearchInput":
        """Accept limit OR top_k, normalize to limit (canonical form)."""
        if self.limit is None and self.top_k is None:
            self.limit = 10  # default
        elif self.limit is None:
            self.limit = self.top_k  # normalize top_k → limit
        elif self.top_k is not None and self.top_k != self.limit:
            raise ValueError(_ERR_TOPK_LIMIT)
        self.top_k = None  # clear alias
        return self


class DiagramSearchInput(BaseModel):
    """Input for diagram_search — semantic search over ASCII / sequence diagrams.

    Searches the ``ascii_diagrams`` Qdrant collection using CLIP text encoding
    so query semantics align with the 512-dim CLIP image vectors stored there.

    **Parameter compatibility:** Accepts BOTH `limit` and `top_k` interchangeably
    to prevent LLM validation errors. Canonical form is `limit`.
    """

    query: str = Field(..., min_length=1, max_length=2000)
    diagram_type: str | None = Field(
        default=None,
        pattern=r"^(ascii|sequence|box_flow)$",
        description=(
            "Optional filter on diagram_type payload field: "
            "'ascii' = plain ASCII art, "
            "'sequence' = UML-style sequence diagrams, "
            "'box_flow' = box-and-arrow flow diagrams. "
            "Omit (null) to search all diagram types."
        ),
    )
    limit: int | None = Field(default=None, ge=1, le=30, description=_DESC_MAX_RESULTS)
    top_k: int | None = Field(default=None, ge=1, le=30, description=_DESC_MAX_ALIAS_LIMIT)

    @field_validator("query", mode="before")
    @classmethod
    def sanitize_query(cls, v: str) -> str:
        return _sanitize_str_field(v)

    @model_validator(mode="after")
    def normalize_result_count(self) -> "DiagramSearchInput":
        """Accept limit OR top_k, normalize to limit (canonical form)."""
        if self.limit is None and self.top_k is None:
            self.limit = 10  # default
        elif self.limit is None:
            self.limit = self.top_k  # normalize top_k → limit
        elif self.top_k is not None and self.top_k != self.limit:
            raise ValueError(_ERR_TOPK_LIMIT)
        # Clear the alias after normalization (optional - keeps payload clean)
        self.top_k = None
        return self


# ── MCP Facade Input Models (MCP-F) ────────────────────────────────────


class AskInput(BaseModel):
    """Input for the `ask` facade tool — intent-level KB question.

    Wraps ``hybrid_search``. There is no difficulty control: difficulty is retired (ETDI §9 OQ#118 (c),
    AC-ETDI-1.0.668) and refused with the named unsupported_capability error.
    """

    query: str
    max_results: int = Field(default=10, ge=1, le=50)

    _retired_controls = model_validator(mode="before")(lambda cls, data: _refuse_retired_search_controls(data))


class SearchInInput(BaseModel):
    """Input for the `search_in` facade tool — shelf-targeted KB search.

    Wraps ``knowledge_refine`` with human-readable shelf names instead of
    raw collection identifiers.
    """

    query: str
    source: str = "textbooks"
    max_results: int = Field(default=5, ge=1, le=30)


class FindCodePatternInput(BaseModel):
    """Input for the `find_code_pattern` facade tool — code example search.

    Wraps ``pattern_search`` with the friendly ``examples`` parameter instead
    of the internal ``pattern_type`` field.
    """

    query: str
    examples: str = "both"


class FoundationSearchInput(BaseModel):
    """Input for the ``foundation_search`` tool — WBS-F7.

    Routes to USS ``/v1/search/foundation`` for mathematical, statistical,
    or theoretical underpinnings of software concepts.

    **Parameter compatibility:** Accepts BOTH ``limit`` and ``top_k``
    interchangeably to prevent LLM validation errors. Canonical form is
    ``limit``.
    """

    query: str = Field(..., min_length=1, max_length=2000)
    domains: list[str] | None = Field(default=None)
    include_graph_neighbors: bool = Field(default=False)
    limit: int | None = Field(default=None, ge=1, le=50, description=_DESC_MAX_RESULTS)
    top_k: int | None = Field(default=None, ge=1, le=50, description=_DESC_MAX_ALIAS_LIMIT)

    @field_validator("query", mode="before")
    @classmethod
    def sanitize_query(cls, v: str) -> str:
        return _sanitize_str_field(v)

    @model_validator(mode="after")
    def normalize_result_count(self) -> "FoundationSearchInput":
        """Accept limit OR top_k, normalize to limit (canonical form)."""
        if self.limit is None and self.top_k is None:
            self.limit = 5  # default
        elif self.limit is None:
            self.limit = self.top_k  # normalize top_k → limit
        elif self.top_k is not None and self.top_k != self.limit:
            raise ValueError(_ERR_TOPK_LIMIT)
        self.top_k = None
        return self


# ── Struct-Analyzer Input Models (Go :8088) ────────────────────────────

# Hosted-intake source snapshot, field source_snapshot (design §5.2.3a, §9 OQ#115 (c), AC-ETDI-1.0.703;
# not snapshot, which sa_evaluate_fitness plus sa_detect_drift use for an architecture snapshot):
# url + commit [+ base_tree + overlay], or fingerprint. Struct-analyzer checks
# its shape; the Admin door passes it through unchanged. Two-door rule: the
# Admin door keeps its path arguments, a snapshot plus a path is refused.
SNAPSHOT_WITH_PATH_ERROR = "send either a source_snapshot or a path, not both (design §5.2.3a)"


def _refuse_snapshot_with_path(source_snapshot: dict | None, *paths: object) -> None:
    """Exactly one source: a source_snapshot or a path (both or neither raises ValueError)."""
    if source_snapshot and any(paths):
        raise ValueError(SNAPSHOT_WITH_PATH_ERROR)
    if not source_snapshot and not any(paths):
        raise ValueError("one of source_snapshot or a path is required (design §5.2.3a)")


class _SnapshotOrPath(BaseModel):
    source_snapshot: dict | None = Field(default=None, description="Hosted-intake source snapshot (design §5.2.3a).")

    _path_fields: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _one_source(self):
        _refuse_snapshot_with_path(self.source_snapshot, *(getattr(self, f) for f in self._path_fields))
        return self


class SAAnalysisInput(_SnapshotOrPath):
    """Input for sa_detect_patterns, sa_detect_boundaries, sa_detect_events, sa_detect_messaging."""

    _path_fields = ("source_path",)
    source_path: str = Field(default="", max_length=5000)
    language: str = Field(default="", description="Source language hint (go, python, etc.)")
    exclude: list[str] | None = Field(default=None, description="Glob patterns to exclude.")


class SADeadCodeInput(_SnapshotOrPath):
    """Input for sa_detect_dead_code."""

    _path_fields = ("source_path",)
    source_path: str = Field(default="", max_length=5000)
    call_graph_paths: list[str] | None = Field(default=None)


class SACallGraphInput(_SnapshotOrPath):
    """Input for sa_build_call_graph."""

    _path_fields = ("source_paths",)
    source_paths: list[str] = Field(default_factory=list)
    include_external: bool = Field(default=False)
    # Drop edges below this confidence; "" keeps every edge.
    min_confidence: Literal["", "high", "medium", "low", "unknown"] = Field(default="")
    repo_id: str = Field(default="")
    # Dependency sources read for what their macros inject, never graphed.
    reference_paths: list[str] = Field(default_factory=list)
    # The page's opaque cursor for the next page of the same request (§9 OQ#149, AC-ETDI-1.0.779); "" asks for page 1.
    cursor: str = Field(default="")
    # The job handle's id, to poll a build too large to answer inline (§9 OQ#149 v1.221, AC-ETDI-1.0.782); "" = no poll.
    job_id: str = Field(default="")

    @model_validator(mode="after")
    def _one_source(self):
        """A poll names its job only (the build's source went with the first request); any other request names one
        source, as every SA tool does."""
        if self.job_id:
            return self
        _refuse_snapshot_with_path(self.source_snapshot, *(getattr(self, f) for f in self._path_fields))
        return self


class SAExtractArchitectureInput(_SnapshotOrPath):
    """Input for sa_extract_architecture."""

    _path_fields = ("source_path",)
    source_path: str = Field(default="", max_length=5000)
    language: str = Field(default="")
    workers: int = Field(default=0, ge=0)
    snapshot_id: str = Field(default="")
    repo_id: str = Field(default="")


class SADriftInput(BaseModel):
    """Input for sa_detect_drift — supply either snapshot dicts or SHA strings."""

    snapshot_a: dict | None = Field(default=None)
    snapshot_b: dict | None = Field(default=None)
    snapshot_a_sha: str = Field(default="")
    snapshot_b_sha: str = Field(default="")


class SAMappingLogInput(_SnapshotOrPath):
    """Input for sa_architecture_mapping_log — single or multiple paths, or a snapshot."""

    _path_fields = ("source_path", "source_paths")
    source_path: str = Field(default="")
    source_paths: list[str] | None = Field(default=None)
    language: str = Field(default="")


class SAPlatformScanInput(BaseModel):
    """Input for sa_platform_scan — scan multiple repos in one pass."""

    repo_paths: list[str] = Field(..., min_length=1)
    workers: int = Field(default=0, ge=0)


class SABatchScanInput(BaseModel):
    """Input for sa_batch_scan — run pattern + boundary + drift in one call."""

    source_paths: list[str] = Field(..., min_length=1)
    violations: list[dict] | None = Field(default=None)
    patterns: list[dict] | None = Field(default=None)
    baseline_json: dict | None = Field(default=None)


class SAFitnessEvalInput(BaseModel):
    """Input for sa_evaluate_fitness."""

    function_id: str = Field(default="")
    function: dict | None = Field(default=None)
    snapshot: dict | None = Field(default=None)


class SAGetFitnessFunctionsInput(BaseModel):
    """Input for sa_get_fitness_functions — no parameters (GET)."""


# ── Context Management Service Input Models (CMS :8086) ────────────────


class CMSWarmupInput(BaseModel):
    """Input for cms_warmup — no parameters."""


class CMSValidateInput(BaseModel):
    """Input for cms_validate — check if content fits within context budget."""

    content: str = Field(..., min_length=1)
    conversation_id: str = Field(default="")


class CMSChunkInput(BaseModel):
    """Input for cms_chunk — split content into context-aware segments."""

    content: str = Field(..., min_length=1)
    conversation_id: str = Field(default="")


class CMSOptimizeInput(BaseModel):
    """Input for cms_optimize — compress/skeletonize content to fit token budget."""

    content: str = Field(..., min_length=1)
    conversation_id: str = Field(default="")
    token_budget: int = Field(default=0, ge=0)


class CMSProcessInput(BaseModel):
    """Input for cms_process — full CMS pipeline: validate → chunk → optimize."""

    content: str = Field(..., min_length=1)
    conversation_id: str = Field(default="")
    token_budget: int = Field(default=0, ge=0)


class CMSGetMetricsInput(BaseModel):
    """Input for cms_get_metrics — retrieve token usage stats for a conversation."""

    conversation_id: str = Field(default="")


class CMSGlossaryDefineInput(BaseModel):
    """Input for cms_glossary_define — add or update a term in the CMS glossary."""

    term: str = Field(..., min_length=1, max_length=500)
    definition: str = Field(..., min_length=1, max_length=5000)
    conversation_id: str = Field(default="")


class CMSGetGlossaryInput(BaseModel):
    """Input for cms_get_glossary — retrieve all glossary terms for a conversation."""

    conversation_id: str = Field(..., min_length=1)


# ── Inference Service Input Models (:8085) ─────────────────────────────


class InferenceInput(BaseModel):
    """Input for the inference tool — local LLM via inference-service-cpp."""

    model: str = Field(default="")
    prompt: str = Field(default="")
    messages: list[dict] | None = Field(default=None)
    max_tokens: int = Field(default=512, ge=1, le=32768)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


# ── Unified-Search-RS Pending Input Models (Rust :8089) ────────────────


class USSRingSearchInput(BaseModel):
    """Input for uss_ring_search — concentric ring search (Rings 1, 2, 3, 5; Ring 4 retired) with MMR fusion."""

    q: str = Field(..., min_length=1, max_length=2000)
    # collection retired (AC-ETDI-1.0.543, v0.479): the rings route never read it; scope is the corpus selector
    # mmr_strategy retired (AC-ETDI-1.0.472, v0.296): MMR is always real cosine; USS-RS refuses the param
    # ETDI-1.0 v0.22 BEH-11.08: se (default) | theory | all; "" leaves the service default (se).
    scope: Literal["", "se", "theory", "all"] = Field(default="")
    # ETDI §9 OQ#69 (d): code plus diagrams beside a ring search (Ring 4 retired)
    include_code_chunks: bool = Field(default=False)
    include_diagrams: bool = Field(default=False)

    @model_validator(mode="before")
    @classmethod
    def refuse_collection(cls, data: Any) -> Any:
        """A call still carrying `collection` is refused naming it, never silently dropped (AC-ETDI-1.0.543)."""
        if isinstance(data, dict) and "collection" in data:
            raise ValueError("collection is no longer accepted by uss_ring_search; use scope (se, theory or all)")
        return data


class USSScientificSearchInput(BaseModel):
    """Input for uss_scientific_search — first-principles / theoretical retrieval.

    **Parameter compatibility:** accepts BOTH `top_k` and `limit` (docs/migration/PARAMETER_STANDARDIZATION.md);
    canonical form is `top_k`, the field USS-RS /v1/search/scientific reads.
    """

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50, description=_DESC_MAX_RESULTS)
    limit: int | None = Field(default=None, ge=1, le=50, description=_DESC_MAX_ALIAS)

    @model_validator(mode="after")
    def normalize_result_count(self) -> "USSScientificSearchInput":
        """Accept top_k OR limit, normalize to top_k (canonical form)."""
        if self.top_k is None and self.limit is None:
            self.top_k = 10  # default
        elif self.top_k is None:
            self.top_k = self.limit  # normalize limit → top_k
        elif self.limit is not None and self.limit != self.top_k:
            raise ValueError(_ERR_TOPK_LIMIT)
        self.limit = None  # clear alias
        return self


class USSEmbedInput(BaseModel):
    """Input for uss_embed — generate vector embedding for text."""

    text: str = Field(..., min_length=1, max_length=10000)


class USSHydrateInput(BaseModel):
    """Input for uss_hydrate — fetch full document payloads by vector IDs."""

    ids: list[str] = Field(..., min_length=1)
    collection: str = Field(default="")


class USSFitnessEvaluateInput(BaseModel):
    """Input for uss_fitness_evaluate — evaluate a single fitness function."""

    function_id: str = Field(default="")
    function: dict | None = Field(default=None)
    snapshot: dict | None = Field(default=None)


class USSFitnessBatchInput(BaseModel):
    """Input for uss_fitness_batch — evaluate multiple fitness functions in one call."""

    requests: list[dict] = Field(..., min_length=1)


#: USS-RS's named graph operations (ETDI-1.0.2988, AC-ETDI-1.0.730, §9 OQ#125 option 4; unified-search-rs 7fc619b
#: graph_ops.rs) — the only graph queries agents send.
GRAPH_OPERATIONS = ("traverse", "chapter_neighbours", "concept_prerequisites", "chapter_passages", "chapter_lookup",
                    "concept_lookup", "find_by_text", "nodes_by_property", "graph_counts", "schema_summary")


class GraphOperationInput(BaseModel):
    """Input for graph_operation — one USS-RS named graph operation; USS-RS checks the params (unknown keys refused)."""

    operation: str
    params: dict = Field(default_factory=dict)

    @field_validator("operation")
    @classmethod
    def known_operation(cls, v: str) -> str:
        if v not in GRAPH_OPERATIONS:
            raise ValueError(f"operation must be one of: {', '.join(GRAPH_OPERATIONS)}")
        return v


class USSGraphQueryInput(BaseModel):
    """Input for uss_graph_query — read-only Cypher query against the knowledge graph."""

    cypher: str = Field(..., min_length=1)
    params: dict | None = Field(default=None)


class USSGraphTraverseInput(BaseModel):
    """Input for uss_graph_traverse — breadth-first traversal from a starting node."""

    start_node: str = Field(..., min_length=1)
    max_depth: int = Field(default=3, ge=1, le=10)
    top_k: int = Field(default=10, ge=1, le=50)


# ── Validation Service (ASCP.VS7) ─────────────────────────────────────────────


class ValidateWBSInput(BaseModel):
    """Input for validate_wbs — validate a WBS document against the ASCP-1.0 rule set."""

    content: str = Field(..., min_length=1, description="Raw WBS markdown content to validate")


class ValidateDesignDocInput(BaseModel):
    """Input for validate_design_doc — validate a design document."""

    content: str = Field(..., min_length=1, description="Raw design document markdown content")
    phase: str = Field(default="", description="Optional SDLC phase hint (e.g. ARCHITECT)")


class SDLCExecuteInput(BaseModel):
    """Input for sdlc_execute — run the full COMP-07→08→09→10 pipeline."""

    wbs_content: str = Field(
        ...,
        min_length=1,
        description="Raw WBS markdown content to execute through the SDLC pipeline",
    )
    config: dict = Field(
        default_factory=dict,
        description="Optional execution config (feature_path, ghk_specs, timeout_s)",
    )
    model_map: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "BEH-04.01 BYOK override: role → model_id mapping. "
            "When non-empty, ModelResolver tier 3 wins and all pipeline LLM calls "
            "route to the user-configured provider (CAP-04 / AC-ASCP.18)."
        ),
    )
