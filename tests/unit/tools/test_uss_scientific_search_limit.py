"""uss_scientific_search accepts `limit` or `top_k` (docs/migration/PARAMETER_STANDARDIZATION.md: every search tool
accepts both, normalised to one canonical name, contradictory values refused). USS-RS POST /v1/search/scientific
(`ScientificSearchRequest`, scientific.rs:19-23) reads `top_k`, so `top_k` is canonical and `limit` its alias."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.tools import uss_scientific_search as tool


def _dispatcher():
    d = MagicMock()
    result = MagicMock()
    result.body = {"results": [], "total": 0, "query": "bayesian inference"}
    result.status_code = 200   # a DispatchResult always carries its HTTP status
    d.dispatch = AsyncMock(return_value=result)
    return d


def _handler(d):
    sanitizer = MagicMock()
    sanitizer.sanitize.side_effect = lambda body: body
    return tool.create_handler(d, sanitizer)


@pytest.mark.asyncio
async def test_limit_is_sent_as_top_k():
    d = _dispatcher()
    await _handler(d)("bayesian inference", limit=5)
    assert d.dispatch.call_args.args[1] == {"query": "bayesian inference", "top_k": 5}


@pytest.mark.asyncio
async def test_top_k_and_the_default_are_unchanged():
    d = _dispatcher()
    await _handler(d)("bayesian inference", top_k=7)
    assert d.dispatch.call_args.args[1] == {"query": "bayesian inference", "top_k": 7}
    await _handler(d)("bayesian inference")
    assert d.dispatch.call_args.args[1] == {"query": "bayesian inference", "top_k": 10}


@pytest.mark.asyncio
async def test_contradictory_limit_and_top_k_are_refused_before_dispatch():
    d = _dispatcher()
    with pytest.raises(ValueError):
        await _handler(d)("bayesian inference", top_k=5, limit=9)
    d.dispatch.assert_not_called()
