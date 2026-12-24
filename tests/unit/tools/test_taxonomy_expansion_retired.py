"""ETDI-1.0.2114 RED (AC-ETDI-1.0.496, OQ#81, design v0.366): taxonomy query expansion stays retired.

- No tool sends ``expand_taxonomy`` to USS-RS, true or false: USS-RS rejects the field with a 400 after its own
  change (ask.py and knowledge_search.py sent ``true``; six other facades sent ``false``).
- A tool that exposes an expansion parameter to agents (hybrid_search, knowledge_search) answers a request for
  expansion with a clear "retired" validation error — never silently ignored.
- The agent-facing descriptions stop promising expansion.
"""

from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[3]

# Every handler that dispatches a hybrid search, with the smallest valid arguments.
CALLS = [
    ("ask", {"query": "fencing tokens"}),
    # ("ask", difficulty=…) dropped: difficulty is retired, refused as unsupported_capability (§9 OQ#118 (c))
    ("knowledge_search", {"query": "fencing tokens"}),
    ("hybrid_search", {"query": "fencing tokens"}),
    ("find_code_pattern", {"query": "retry with backoff"}),
    ("knowledge_refine", {"query": "fencing tokens"}),
    ("pattern_search", {"query": "circuit breaker"}),
    ("search_in", {"query": "fencing tokens"}),
    ("diagram_search", {"query": "event sourcing"}),
    ("semantic_search", {"query": "fencing tokens"}),
]


def _handler(tool: str):
    import importlib

    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(return_value=MagicMock(body={"results": [{"id": "ch-1", "payload": {}}], "execution_status": "complete", "retrieval_outcome": "results"},
                                                           status_code=200, elapsed_ms=1.0))
    return importlib.import_module(f"src.tools.{tool}").create_handler(dispatcher, MagicMock(sanitize=lambda b: b)), \
        dispatcher


@pytest.mark.asyncio
@pytest.mark.parametrize("tool,args", CALLS)
async def test_no_tool_sends_expand_taxonomy(tool, args):
    handler, dispatcher = _handler(tool)
    await handler(**copy.deepcopy(args))

    for call in dispatcher.dispatch.await_args_list:
        assert "expand_taxonomy" not in call.args[1], f"{tool} still sends expand_taxonomy"


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["hybrid_search", "knowledge_search"])
async def test_requesting_expansion_is_a_clear_retired_error(tool):
    from src.security.tool_errors import _validation_text

    handler, dispatcher = _handler(tool)
    with pytest.raises(ValidationError) as caught:
        await handler(query="fencing tokens", expand_taxonomy=True)

    text = _validation_text(caught.value)   # exactly what the agent reads (AC-ETDI-1.0.448 middleware)
    assert "expand_taxonomy" in text and "retired" in text
    dispatcher.dispatch.assert_not_awaited()


@pytest.mark.asyncio
async def test_knowledge_search_default_no_longer_asks_for_expansion():
    """knowledge_search's parameter defaulted to true; a call that names nothing must not fail as 'retired'."""
    handler, dispatcher = _handler("knowledge_search")
    await handler(query="fencing tokens")
    dispatcher.dispatch.assert_awaited_once()


def test_descriptions_no_longer_promise_expansion():
    tools = {t["name"]: t for t in yaml.safe_load((ROOT / "config" / "tools.yaml").read_text())["tools"]}
    for name in ("knowledge_search", "ask"):
        text = (tools[name].get("description", "") + " " + tools[name].get("when_to_use", "")).lower()
        assert "expansion on" not in text and "with taxonomy expansion" not in text, name
