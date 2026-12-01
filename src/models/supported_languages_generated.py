"""Generated from ai-platform-data/contracts/supported_languages.toml. Do not edit.

Regenerate: python scripts/contracts/supported_languages.py generate --poc-root ~/POC
(in ai-platform-data). Pinned copy of the source: contracts/supported_languages.toml.
"""

SOURCE_SHA256 = "8be26b155bc3f13bf8b06ca12baed3ab9f227c3e72ea4fc2d76543b4d644964b"

#: Supported end to end (tier supported_e2e).
SUPPORTED_E2E: tuple[str, ...] = (
    "c",
    "cpp",
    "csharp",
    "elixir",
    "go",
    "groovy",
    "haskell",
    "java",
    "javascript",
    "kotlin",
    "lua",
    "objc",
    "ocaml",
    "php",
    "python",
    "ruby",
    "rust",
    "scala",
    "shell",
    "sql",
    "typescript",
    "zig",
)

#: Named but not supported end to end (tier recognised).
RECOGNISED: tuple[str, ...] = ("r",)

#: Tier awaits the user's decision; capability lists below still apply.
PENDING: tuple[str, ...] = ("swift",)

#: struct-analyzer-service has a tree-sitter grammar.
SAS_GRAMMAR: tuple[str, ...] = (
    "c",
    "cpp",
    "csharp",
    "elixir",
    "go",
    "groovy",
    "haskell",
    "java",
    "javascript",
    "kotlin",
    "lua",
    "objc",
    "ocaml",
    "php",
    "python",
    "ruby",
    "rust",
    "scala",
    "swift",
    "typescript",
    "zig",
)

#: audit-service has a tree-sitter grammar.
AUDIT_TREE_SITTER: tuple[str, ...] = (
    "c",
    "cpp",
    "csharp",
    "elixir",
    "go",
    "groovy",
    "haskell",
    "java",
    "javascript",
    "kotlin",
    "lua",
    "objc",
    "ocaml",
    "php",
    "python",
    "ruby",
    "rust",
    "scala",
    "typescript",
    "zig",
)

#: audit-service grammar status awaits the user's decision.
AUDIT_TREE_SITTER_PENDING: tuple[str, ...] = ("swift",)

#: audit-service /v1/audit/scan AST + regex tier.
AUDIT_SCAN_AST: tuple[str, ...] = (
    "c",
    "cpp",
    "csharp",
    "elixir",
    "go",
    "groovy",
    "haskell",
    "java",
    "javascript",
    "kotlin",
    "lua",
    "objc",
    "ocaml",
    "php",
    "python",
    "ruby",
    "rust",
    "scala",
    "typescript",
    "zig",
)

#: audit-service /v1/audit/scan regex-only tier.
AUDIT_SCAN_REGEX: tuple[str, ...] = (
    "shell",
    "swift",
)

#: audit-service AST pattern-compliance auditors.
AUDIT_AST_COMPLIANCE: tuple[str, ...] = ("python",)

#: COS LanguageDetector keyword heuristics (canonical names).
COS_HEURISTIC: tuple[str, ...] = (
    "c",
    "cpp",
    "csharp",
    "go",
    "java",
    "javascript",
    "python",
    "ruby",
    "rust",
    "shell",
    "sql",
    "typescript",
)

#: COS LanguageDetector tree-sitter subset (only when installed).
COS_TREE_SITTER: tuple[str, ...] = (
    "go",
    "java",
    "javascript",
    "python",
)

#: Label states: not languages, never tiers.
LABEL_STATES: tuple[str, ...] = (
    "unsupported",
    "unknown",
    "ambiguous",
)

#: Other names each language is accepted under.
ALIASES: dict[str, str] = {
    "bash": "shell",
    "c++": "cpp",
    "cs": "csharp",
    "ex": "elixir",
    "js": "javascript",
    "kt": "kotlin",
    "ml": "ocaml",
    "rb": "ruby",
    "rs": "rust",
    "ts": "typescript",
}

#: Display names.
DISPLAY: dict[str, str] = {
    "c": "C",
    "cpp": "C++",
    "csharp": "C#",
    "elixir": "Elixir",
    "go": "Go",
    "groovy": "Groovy",
    "haskell": "Haskell",
    "java": "Java",
    "javascript": "JavaScript",
    "kotlin": "Kotlin",
    "lua": "Lua",
    "objc": "Objective-C",
    "ocaml": "OCaml",
    "php": "PHP",
    "python": "Python",
    "r": "R",
    "ruby": "Ruby",
    "rust": "Rust",
    "scala": "Scala",
    "shell": "Shell",
    "sql": "SQL",
    "swift": "Swift",
    "typescript": "TypeScript",
    "zig": "Zig",
}


def canonical(name: str) -> str | None:
    """The listed language a name or alias stands for; None if it is not listed."""
    key = name.lower()
    if key in DISPLAY:
        return key
    return ALIASES.get(key)
