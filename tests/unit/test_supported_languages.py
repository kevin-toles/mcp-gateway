"""The gateway's language lists equal the generated lists (OQ#110 (b) Q1, AC-.488).

The gateway enforces no language set: `language` is passed through to audit-service. Its tool descriptions name
audit-service's lists, so those names must equal the lists generated from ai-platform-data/contracts/
supported_languages.toml. CI has no cross-repo access, so src/models/supported_languages_generated.py carries the
sha256 of the source, and the pinned copy in contracts/ must hash to it.
"""

import hashlib
import importlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINNED = ROOT / "contracts" / "supported_languages.toml"
GENERATED = ROOT / "src" / "models" / "supported_languages_generated.py"


def _gen():
    assert GENERATED.is_file(), f"{GENERATED.relative_to(ROOT)} not generated"
    return importlib.import_module("src.models.supported_languages_generated")


def _named(gen, text: str) -> set[str]:
    """Listed languages whose display name appears in `text` as a word."""
    return {n for n, d in gen.DISPLAY.items() if re.search(rf"(?<![\w+#-]){re.escape(d)}(?![\w+#])", text, re.I)}


def _tiers(gen, doc: str) -> tuple[int, set[str], set[str]]:
    """(count stated, tree-sitter tier languages, regex-only tier languages) as a description names them."""
    m = re.search(r"(\d+) tree-sitter languages[:\s(]+(.*?)(?:\)|\.\s)(.*?)Every scanned", " ".join(doc.split()))
    assert m, "description no longer states the scan tiers"
    return int(m.group(1)), _named(gen, m.group(2)), _named(gen, m.group(3))


def test_generated_lists_carry_the_pinned_source_hash():
    gen = _gen()
    assert hashlib.sha256(PINNED.read_bytes()).hexdigest() == gen.SOURCE_SHA256


def test_codebase_scan_descriptions_name_the_generated_tiers():
    gen = _gen()
    from src.models.schemas import AuditCodebaseScanInput
    from src.tools import audit_codebase_scan

    for doc in (AuditCodebaseScanInput.__doc__, audit_codebase_scan.__doc__):
        count, tree_sitter, regex_only = _tiers(gen, doc)
        assert (count, tree_sitter) == (len(gen.AUDIT_TREE_SITTER), set(gen.AUDIT_TREE_SITTER))
        assert regex_only == set(gen.AUDIT_SCAN_REGEX)


def test_quality_scan_language_hint_names_the_ast_compliance_list():
    gen = _gen()
    from src.models.schemas import AuditQualityScanInput

    hint = AuditQualityScanInput.model_fields["language"].description
    assert _named(gen, hint) == set(gen.AUDIT_AST_COMPLIANCE)
