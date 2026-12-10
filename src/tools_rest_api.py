"""Tools REST API — LLM-friendly HTTP endpoint for tool calls.

Adds a REST endpoint at ``POST /api/v1/tools/{tool_name}`` that wraps
the existing ``ToolDispatcher`` dispatch pipeline.  This allows LLM
agents to call tools via simple HTTP POST instead of MCP's SSE protocol.

Usage via cURL::

    curl -X POST "http://localhost:8087/api/v1/tools/convert_pdf" \\
      -H "Content-Type: application/json" \\
      -d '{"input_path": "...", "output_path": "..."}'
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from src.core.errors import BackendErrorResult
from src.tool_dispatcher import ToolDispatcher
from src.tool_registry import _INPUT_MODELS
from src.tools import (
    batch_enrich_metadata as batch_enrich_metadata_tool,
    batch_extract_metadata as batch_extract_metadata_tool,
    convert_pdf_to_json as convert_pdf_to_json_tool,
)
from src.security import tool_errors
from src.security.output_sanitizer import OutputSanitizer

logger = logging.getLogger(__name__)


def _apply_first_alias(payload: dict[str, Any], canonical: str, aliases: list[str]) -> None:
    """Copy first present alias value into canonical key (and remove alias key)."""
    if canonical in payload:
        return
    for alias in aliases:
        if alias in payload:
            payload[canonical] = payload.pop(alias)
            return


def _path_aliases(field_name: str) -> list[str]:
    """Return alias candidates for *_path fields."""
    prefix = field_name[: -len("_path")]
    aliases = [f"{prefix}_file", f"{prefix}_json_path", "path", "file_path"]
    if field_name == "input_path":
        aliases.extend(["json_path", "source_path", "input_file"])
    elif field_name == "output_path":
        aliases.extend(["out_path", "dest_path", "destination_path", "output_file"])
    return aliases


def _dir_aliases(field_name: str) -> list[str]:
    """Return alias candidates for *_dir fields."""
    prefix = field_name[: -len("_dir")]
    aliases = [f"{prefix}_directory", f"{prefix}_path", "dir_path", "directory"]
    if field_name == "input_dir":
        aliases.append("source_dir")
    elif field_name == "output_dir":
        aliases.extend(["dest_dir", "destination_dir", "out_dir"])
    return aliases


def _aliases_for_field(field_name: str) -> list[str]:
    """Return convention-based alias candidates for a canonical field name."""
    aliases: list[str] = []

    # Result count compatibility used broadly across search-like tools.
    if field_name == "top_k":
        aliases.extend(["limit", "k", "max_results"])
    elif field_name == "limit":
        aliases.extend(["top_k", "k", "max_results"])

    # Query compatibility for conversational callers.
    if field_name == "query":
        aliases.extend(["q", "question", "prompt"])

    # Generic path conventions.
    if field_name.endswith("_path"):
        aliases.extend(_path_aliases(field_name))

    # Generic directory conventions.
    if field_name.endswith("_dir"):
        aliases.extend(_dir_aliases(field_name))

    # De-duplicate while preserving order.
    deduped: list[str] = []
    seen: set[str] = set()
    for item in aliases:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def _normalize_rest_payload(tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize common legacy/alias REST payload keys before dispatch.

    This keeps tool calls resilient to natural-language key drift
    (e.g., json_path vs input_path) without changing backend contracts.
    """
    normalized = dict(payload)
    input_model = _INPUT_MODELS.get(tool_name)
    model_fields = set(input_model.model_fields.keys()) if input_model else set()

    for canonical in model_fields:
        _apply_first_alias(normalized, canonical, _aliases_for_field(canonical))

    # Common paging/result-count compatibility.
    if "top_k" in model_fields and "top_k" not in normalized and "limit" in normalized:
        normalized["top_k"] = normalized.get("limit")
    if "limit" in model_fields and "limit" not in normalized and "top_k" in normalized:
        normalized["limit"] = normalized.get("top_k")

    # Common list-vs-scalar normalization.
    if "collections" in model_fields and isinstance(normalized.get("collections"), str):
        normalized["collections"] = [normalized["collections"]]

    # Backward compatibility for older clients/prompts.
    if tool_name == "extract_book_metadata":
        if "input_path" not in normalized and "json_path" in normalized:
            normalized["input_path"] = normalized.pop("json_path")

    return normalized


async def _preflight_after_wake(dispatcher: ToolDispatcher, tool_name: str) -> None:
    """The diagnostics preflight, after the request has woken its backend (lifecycle bug, 2026-11-29: valid requests
    drive service lifecycle — a health check never refuses first). If the backend is not healthy, wake it through the
    same HWC path dispatch uses (``ToolDispatcher._try_auto_start``: POST :8079/activity/{svc}?wait=true), then
    preflight again; a backend still unhealthy after the wake raises the preflight's RuntimeError."""
    from src.core.config import Settings
    from src.preflight import _service_base_url, preflight_check
    from src.tool_dispatcher import _TOOL_SERVICE_NAMES

    settings = Settings()
    try:
        await preflight_check(tool_name, settings)
        return
    except RuntimeError:
        service = _TOOL_SERVICE_NAMES.get(tool_name)
        base_url = _service_base_url(str(service), settings) if service else None
        if not base_url:
            raise
        await dispatcher._try_auto_start(str(service), base_url)
    await preflight_check(tool_name, settings)


async def _call_external(dispatcher: ToolDispatcher, tool_name: str, payload: dict[str, Any],
                         request: Request | None = None) -> JSONResponse:
    """An external tool over REST goes through its own handler, exactly as over MCP (AC-ETDI-1.0.443, BEH-11.11 step
    8): input validation plus argument mapping, ExternalContract outbound plus projection, coarse errors. A bad
    argument is ``invalid_request`` naming no field (the validation text goes to the audit log); USS-RS's own error
    text never reaches the caller."""
    import importlib

    handler = importlib.import_module(f"src.tools.{tool_name}").create_handler(dispatcher, OutputSanitizer())
    token = tool_errors.begin_call(reuse=True)   # AC-ETDI-1.0.451: one id with the HTTP request's own entry
    try:
        return await _run_external(handler, tool_name, payload, request)
    finally:
        tool_errors.end_call(token)


async def _run_external(handler, tool_name: str, payload: dict[str, Any], request: Request | None = None) -> JSONResponse:
    from fastmcp.exceptions import ToolError
    from pydantic import ValidationError

    if request is not None:   # AC-ETDI-1.0.481: a full audit entry carries the arguments (secret values redacted)
        request.state.audit_input = payload

    from src.core.errors import UnsupportedCapabilityError

    try:
        tool_errors.refuse_retired_controls(tool_name, payload)   # AC-ETDI-1.0.668: before the handler, by name
        body = await handler(**payload)
    except UnsupportedCapabilityError as exc:
        tool_errors._audit_error(tool_name, exc.http_status, exc.code, {"refused": exc.parameter})
        return JSONResponse(status_code=exc.http_status, content=tool_errors.unsupported_capability_body(exc))
    except (ValidationError, TypeError) as exc:
        tool_errors._audit_error(tool_name, 400, "invalid_request",
                                       {"refused": "bad argument on the REST route", "detail": str(exc)})
        return JSONResponse(status_code=400, content={"error": "invalid_request"})
    except BackendErrorResult as exc:   # AC-ETDI-1.0.715: USS-RS's error answers with its own status plus body
        return JSONResponse(status_code=exc.status_code,
                            content={"tool": tool_name, "status_code": exc.status_code, "body": exc.body})
    except ToolError as exc:
        message = str(exc)
        status = getattr(exc, "http_status", None) or tool_errors.COARSE_HTTP_STATUS.get(message, 500)
        return JSONResponse(status_code=status, content={"error": message})
    if request is not None:   # AC-ETDI-1.0.481: and the result body, which decides an empty call
        request.state.audit_result = body
    if isinstance(body, dict) and set(body) == {"error"}:
        return JSONResponse(status_code=tool_errors.COARSE_HTTP_STATUS.get(body["error"], 500), content=body)
    return JSONResponse(status_code=200, content={"tool": tool_name, "body": body})


def _validate_rest_payload(tool_name: str, payload: dict[str, Any],
                           request: Request | None) -> dict[str, Any] | JSONResponse:
    """Run the tool's input model on a raw-dispatched REST body (AC-ETDI-1.0.555): the body, for the tool's own handler
    to map onto its backend payload (AC-ETDI-1.0.557), or a coarse 400 if the model refuses it."""
    from pydantic import ValidationError

    model = _INPUT_MODELS.get(tool_name)
    if model is None:
        return payload
    try:
        model.model_validate(payload)
    except (ValidationError, ValueError, TypeError) as exc:
        return _refuse_rest_argument(tool_name, payload, exc, request)
    return payload


def _refuse_rest_argument(tool_name: str, payload: dict[str, Any], exc: Exception,
                          request: Request | None) -> JSONResponse:
    """A coarse 400 invalid_request naming no field (AC-.452); the validation text goes to the audit log only."""
    tool_errors._audit_error(tool_name, 400, "invalid_request",
                             {"refused": "bad argument on the REST route", "detail": str(exc)})
    if request is not None:   # AC-ETDI-1.0.481: the full entry carries the arguments (secrets redacted) and result
        request.state.audit_input = payload
        request.state.audit_result = {"error": "invalid_request"}
    return JSONResponse(status_code=400, content={"error": "invalid_request"})


def _drop_resolved_paging_alias(handler: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """_normalize_rest_payload copies limit into top_k (or back) for the model; the handler takes one of the two, so the
    copy it does not take is dropped when it only repeats the one it does. Any other unknown argument still refuses."""
    import inspect

    params = inspect.signature(handler).parameters
    payload = dict(payload)
    for alias, canonical in (("limit", "top_k"), ("top_k", "limit")):
        if alias in payload and alias not in params and canonical in params and payload.get(canonical) == payload[alias]:
            payload.pop(alias)
    return payload


class _RecordingDispatcher:
    """The real dispatcher, recording the last backend result a handler got — the REST envelope's status_code and
    elapsed_ms come from it (AC-ETDI-1.0.465: a backend error answers with its own status)."""

    def __init__(self, dispatcher: ToolDispatcher) -> None:
        self._dispatcher = dispatcher
        self.last = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dispatcher, name)

    async def dispatch(self, *args: Any, **kwargs: Any) -> Any:
        self.last = await self._dispatcher.dispatch(*args, **kwargs)
        return self.last


def create_tools_router(dispatcher: ToolDispatcher) -> APIRouter:
    """Create a router with a REST endpoint for each tool in the dispatcher.

    Args:
        dispatcher: The ToolDispatcher instance with a populated route table.

    Returns:
        FastAPI APIRouter mounted at ``/api/v1/tools``.
    """
    router = APIRouter(prefix="/api/v1/tools", tags=["tools"])

    @router.get("/")
    async def list_tools() -> dict:
        """List all available tools — names and timeouts only, never a backend host, port or route (AC-ETDI-1.0.447)."""
        routes = dispatcher.routes
        return {
            "tools": [
                {
                    "name": name,
                    "timeout": route.timeout,
                }
                for name, route in sorted(routes.items())
            ],
            "count": len(routes),
        }


    @router.post(
        "/{tool_name:path}",
        responses={
            404: {"description": "Tool not found"},
            502: {"description": "Tool dispatch failed"},
            503: {"description": "Preflight dependency check failed"},
        },
    )
    async def call_tool(tool_name: str, payload: dict[str, Any], request: Request, diagnostics: bool = False) -> dict:
        """Call a tool by name via REST (LLM-friendly). Preflight check is diagnostics-only."""
        from src.core.config import Settings
        from src.preflight import preflight_check

        # AC-ETDI-1.0.452 (v0.268): an external tool goes to its own handler before any route lookup — ask and
        # search_in have no dispatcher route of their own. The opt-in diagnostics preflight runs for it too (v0.269); a
        # failure is a coarse 503 "unavailable", the preflight's text (it names the service) to the audit log only.
        # The preflight wakes a cold backend through HWC first (_preflight_after_wake).
        if tool_name in tool_errors.RETIRED_TOOLS:   # AC-ETDI-1.0.501: 410 Gone, naming the replacement
            tool_errors._audit_error(tool_name, 410, "not_found", {"retired": tool_name})
            return JSONResponse(status_code=410, content={"error": tool_errors.retired_text(tool_name)})
        if tool_name in tool_errors.HANDLER_TOOLS:
            if diagnostics:
                try:
                    await _preflight_after_wake(dispatcher, tool_name)
                except RuntimeError as e:
                    tool_errors._audit_error(tool_name, 503, "unavailable", {"preflight": str(e)})
                    return JSONResponse(status_code=503, content={"error": "unavailable"})
            return await _call_external(dispatcher, tool_name, payload, request)

        route = dispatcher.get_route(tool_name)
        if route is None:
            # AC-ETDI-1.0.452: coarse, naming no tool — neither the one asked for nor the catalogue (GET / lists names)
            return JSONResponse(status_code=404, content={"error": "not_found"})

        # Preflight dependency-state check: diagnostics only
        if diagnostics:
            try:
                await _preflight_after_wake(dispatcher, tool_name)
            except RuntimeError as e:
                raise HTTPException(status_code=503, detail=str(e)) from e

        payload = _normalize_rest_payload(tool_name, payload)
        # AC-ETDI-1.0.555 (v0.505): the tool's own input model runs before dispatch, as it does on MCP. A body that fails
        # it is a coarse 400 invalid_request naming no field (AC-.452), its validation text in the audit only; a valid
        # body goes on to the tool's own handler (AC-ETDI-1.0.557).
        payload = _validate_rest_payload(tool_name, payload, request)
        if isinstance(payload, JSONResponse):
            return payload
        logger.info("REST tool call: %s (payload: %s)", tool_name, payload)

        # Intercept tools that use local handlers (not backend dispatch)
        _local_handlers = {
            "convert_pdf": convert_pdf_to_json_tool,
            "convert_pdf_to_json": convert_pdf_to_json_tool,
            "batch_extract_metadata": batch_extract_metadata_tool,
            "batch_enrich_metadata": batch_enrich_metadata_tool,
        }
        if tool_name in _local_handlers:
            sanitizer = OutputSanitizer()
            handler = _local_handlers[tool_name].create_handler(dispatcher, sanitizer)
            body = await handler(**payload)
            return {
                "tool": tool_name,
                "status_code": 200,
                "body": body,
                "elapsed_ms": 0,
            }

        # AC-ETDI-1.0.557 (v0.509): the backend is reached through the tool's own MCP handler, so REST and MCP send one
        # payload contract per tool; the envelope stays {tool, status_code, body, elapsed_ms}, the handler's result as body
        from fastmcp.exceptions import ToolError
        from pydantic import ValidationError

        from src.server import _HANDLER_FACTORIES

        recorder = _RecordingDispatcher(dispatcher)
        handler = _HANDLER_FACTORIES[tool_name](recorder, OutputSanitizer())
        payload = _drop_resolved_paging_alias(handler, payload)
        try:
            body = await handler(**payload)
        except (ValidationError, TypeError) as exc:
            return _refuse_rest_argument(tool_name, payload, exc, request)
        except BackendErrorResult as exc:   # AC-.712/.714: a backend error answers with its own status plus body
            body = exc.body
        except ToolError as exc:
            coarse = str(exc)
            return JSONResponse(status_code=tool_errors.COARSE_HTTP_STATUS.get(coarse, 500), content={"error": coarse})
        except Exception as exc:
            logger.exception("Tool dispatch failed for %s", tool_name)
            raise HTTPException(
                status_code=502,
                detail=f"Tool '{tool_name}' dispatch failed: {exc}",
            ) from exc

        result = recorder.last
        status_code = result.status_code if result is not None else 200
        request.state.audit_status_code = status_code   # AC-ETDI-1.0.451: audit the backend's real outcome
        request.state.audit_input = payload   # AC-ETDI-1.0.481: a full entry's arguments (secret values redacted)
        request.state.audit_result = body   # and its result body, which decides an empty call
        wrapper = {
            "tool": tool_name,
            "status_code": status_code,
            "body": body,
            "elapsed_ms": result.elapsed_ms if result is not None else 0,
        }
        # AC-ETDI-1.0.465: a backend error answers with its own status, never a 200 wrapper around it
        return JSONResponse(status_code=status_code if status_code >= 400 else 200, content=wrapper)

    return router
