"""Standalone asynchronous middleware proxy for an existing Basalt container.

Intercepts OpenAI-compatible ``/v1/chat/completions`` and ``/v1/completions``
requests to apply idempotent prompt pruning and KV-cache-friendly watermark
compaction, transparently passing through ``/v1/models`` and ``/health`` and
supporting unbuffered Server-Sent Events (SSE) streaming.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import time
import traceback
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator
from urllib.parse import quote, urlparse

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from config import ProxySettings
from optimizer import ContextOptimizer, OptimizationMetrics

# RFC 9110 hop-by-hop headers (plus Expect) that must never be forwarded across proxies
_HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "connection",
        "expect",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)

# Forwarding headers stripped on ingress to prevent client spoofing
_UNTRUSTED_FORWARDED_HEADERS: frozenset[str] = frozenset(
    {
        "forwarded",
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-proto",
    }
)

# Strict allowlist for /v1/models/{model_id} to block path/encoding traversal
_SAFE_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._:@/-]+$")

# Candidate JSON keys used by Basalt / vLLM / llama.cpp / OpenAI-compatible /v1/models
_CONTEXT_WINDOW_KEYS: tuple[str, ...] = (
    "max_model_len",
    "context_length",
    "max_context",
    "max_context_length",
    "n_ctx",
    "n_ctx_train",
)

logger = logging.getLogger("basalt_proxy")


class _JsonDepthExceededError(ValueError):
    """Raised when an incoming JSON object exceeds the configured nesting depth."""


def _configure_logging(level: str) -> None:
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s %(levelname)s [%(name)s] %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S%z",
        )
        handler.setFormatter(formatter)
        root.addHandler(handler)
    root.setLevel(logging.WARNING)
    logger.setLevel(level)
    logging.getLogger("basalt_proxy.optimizer").setLevel(level)
    # Prevent third-party HTTP libraries from dumping auth headers at DEBUG level
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def _sanitize_url_for_log(url: str) -> str:
    """Strip query strings, fragments, and userinfo before writing URLs to logs."""
    parsed = urlparse(url)
    host = parsed.hostname or ""
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{host}{port}{parsed.path}"


def _validate_json_depth(obj: Any, max_depth: int) -> None:
    """Iterative O(N) nesting-depth check so deeply nested payloads cannot trigger RecursionError."""
    stack: list[tuple[Any, int]] = [(obj, 1)]
    while stack:
        current, depth = stack.pop()
        if depth > max_depth:
            raise _JsonDepthExceededError(
                f"JSON nesting depth exceeds maximum allowed depth of {max_depth}"
            )
        if isinstance(current, dict):
            next_depth = depth + 1
            for val in current.values():
                if isinstance(val, (dict, list)):
                    stack.append((val, next_depth))
        elif isinstance(current, list):
            next_depth = depth + 1
            for item in current:
                if isinstance(item, (dict, list)):
                    stack.append((item, next_depth))


def _parse_json_object_bounded(raw_body: bytes, max_depth: int) -> dict[str, Any]:
    payload = json.loads(raw_body)
    if not isinstance(payload, dict):
        raise ValueError("JSON root must be an object")
    _validate_json_depth(payload, max_depth)
    return payload


def _serialize_json_compact(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _extract_context_window(models_payload: Any) -> int | None:
    """Extract a positive integer context window from a ``/v1/models`` response."""
    if not isinstance(models_payload, dict):
        return None

    entries: list[dict[str, Any]] = []
    data = models_payload.get("data")
    if isinstance(data, list):
        entries.extend(item for item in data if isinstance(item, dict))
    models_list = models_payload.get("models")
    if isinstance(models_list, list):
        entries.extend(item for item in models_list if isinstance(item, dict))
    entries.append(models_payload)

    for entry in entries:
        for key in _CONTEXT_WINDOW_KEYS:
            val = entry.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
        meta = entry.get("meta")
        if isinstance(meta, dict):
            for key in _CONTEXT_WINDOW_KEYS:
                val = meta.get(key)
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    return val
    return None


async def _detect_basalt_context_window(
    client: httpx.AsyncClient,
    settings: ProxySettings,
) -> int | None:
    """Probe Basalt's ``/v1/models`` endpoint once at startup to auto-detect context length."""
    url = f"{settings.basalt_upstream_url}/v1/models"
    safe_url = _sanitize_url_for_log(url)
    headers: dict[str, str] = {"Accept": "application/json"}
    if upstream_host := os.getenv("BASALT_UPSTREAM_HOST_HEADER", "").strip():
        headers["Host"] = upstream_host
    api_key = settings.basalt_api_key.get_secret_value()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        resp = await client.get(url, headers=headers, timeout=settings.startup_probe_timeout)
        if resp.status_code != 200:
            logger.info(
                "Context auto-detection probe %s returned HTTP %d; "
                "using MAX_CONTEXT_TOKENS=%d.",
                safe_url,
                resp.status_code,
                settings.max_context_tokens,
            )
            return None
        payload = resp.json()
        detected = _extract_context_window(payload)
        if detected is not None:
            logger.info(
                "Auto-detected Basalt context window from /v1/models: %d tokens.",
                detected,
            )
            return detected
        logger.info(
            "Basalt /v1/models did not advertise a context-length field; "
            "falling back to MAX_CONTEXT_TOKENS=%d.",
            settings.max_context_tokens,
        )
        return None
    except Exception as exc:
        logger.warning(
            "Context auto-detection probe to %s failed (%s); "
            "falling back to MAX_CONTEXT_TOKENS=%d.",
            safe_url,
            type(exc).__name__,
            settings.max_context_tokens,
        )
        return None


def _build_upstream_headers(
    request: Request,
    *,
    body_length: int | None = None,
    force_json_content_type: bool = False,
    disable_upstream_compression: bool = False,
    strip_content_encoding: bool = False,
) -> list[tuple[str, str]]:
    """Filter hop-by-hop headers while preserving multi-valued headers and exact Content-Length."""
    connection_tokens: set[str] = set()
    for conn_val in request.headers.getlist("connection"):
        for token in conn_val.split(","):
            cleaned = token.strip().lower()
            if cleaned:
                connection_tokens.add(cleaned)

    excluded = (
        _HOP_BY_HOP_HEADERS
        | _UNTRUSTED_FORWARDED_HEADERS
        | connection_tokens
        | {"host", "content-length"}
    )
    if strip_content_encoding:
        excluded = excluded | {"content-encoding"}
    if disable_upstream_compression:
        excluded = excluded | {"accept-encoding"}

    headers: list[tuple[str, str]] = []
    has_content_type = False

    for name, value in request.headers.items():
        lower = name.lower()
        if lower in excluded:
            continue
        if lower == "content-type":
            has_content_type = True
        headers.append((name, value))

    if disable_upstream_compression:
        headers.append(("Accept-Encoding", "identity"))

    if force_json_content_type and not has_content_type:
        headers.append(("Content-Type", "application/json"))

    if body_length is not None:
        headers.append(("Content-Length", str(body_length)))

    if upstream_host := os.getenv("BASALT_UPSTREAM_HOST_HEADER", "").strip():
        headers.append(("Host", upstream_host))

    return headers


def _apply_downstream_headers(
    response: Response,
    upstream_headers: httpx.Headers,
    *,
    status_code: int,
    streaming: bool,
    body_length: int | None = None,
) -> None:
    """Copy safe upstream headers onto the FastAPI Response preserving multi-valued headers."""
    connection_tokens: set[str] = set()
    for conn_val in upstream_headers.get_list("connection"):
        for token in conn_val.split(","):
            cleaned = token.strip().lower()
            if cleaned:
                connection_tokens.add(cleaned)

    # httpx decodes content-encoding on aiter_bytes(), so strip it along with old length
    excluded = _HOP_BY_HOP_HEADERS | connection_tokens | {"content-encoding", "content-length"}
    seen_cache_control = False
    has_content_type = False

    for name, value in upstream_headers.multi_items():
        lower = name.lower()
        if lower in excluded:
            continue
        if lower == "content-type":
            has_content_type = True
            response.headers["content-type"] = value
            continue
        if lower == "cache-control":
            seen_cache_control = True
        response.headers.append(name, value)

    if streaming:
        response.headers["X-Accel-Buffering"] = "no"
        if not seen_cache_control:
            response.headers["Cache-Control"] = "no-cache"
        if not has_content_type:
            response.headers["Content-Type"] = "text/event-stream"
    elif body_length is not None and not (100 <= status_code < 200 or status_code in {204, 304}):
        response.headers["Content-Length"] = str(body_length)


def _error_response(
    status_code: int,
    message: str,
    *,
    error_type: str,
    code: str,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "code": code,
            }
        },
    )


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    """Read request body with an upper byte bound to prevent memory exhaustion."""
    content_length_hdr = request.headers.get("content-length")
    if content_length_hdr is not None:
        try:
            declared = int(content_length_hdr)
        except ValueError:
            declared = -1
        if declared > max_bytes:
            raise OverflowError(f"Request body exceeds limit of {max_bytes} bytes")

    chunks: list[bytes] = []
    received = 0
    async for chunk in request.stream():
        received += len(chunk)
        if received > max_bytes:
            raise OverflowError(f"Request body exceeds limit of {max_bytes} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


async def _read_bounded_upstream_body(upstream_resp: httpx.Response, max_bytes: int) -> bytes:
    """Read non-streaming upstream response with a strict decoded-byte cap."""
    chunks: list[bytes] = []
    received = 0
    async for chunk in upstream_resp.aiter_bytes():
        received += len(chunk)
        if received > max_bytes:
            raise OverflowError(f"Upstream response body exceeds limit of {max_bytes} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def _log_request_metrics(
    *,
    endpoint: str,
    stream: bool,
    metrics: OptimizationMetrics,
    total_proxy_overhead_ms: float,
) -> None:
    record = {
        "event": "proxy_request_optimized",
        "endpoint": endpoint,
        "stream": stream,
        "original_tokens": metrics.original_tokens,
        "compacted_tokens": metrics.compacted_tokens,
        "max_context_tokens": metrics.max_context_tokens,
        "fill_ratio_before": metrics.fill_ratio_before,
        "fill_ratio_after": metrics.fill_ratio_after,
        "compaction_tier": metrics.compaction_tier,
        "tokens_saved": metrics.tokens_saved,
        "pct_saved": metrics.pct_saved,
        "pruned": metrics.pruned,
        "fail_open": metrics.fail_open,
        "proxy_overhead_ms": round(total_proxy_overhead_ms, 3),
    }
    logger.info("metrics %s", json.dumps(record, separators=(",", ":")))


async def _forward_to_upstream(
    *,
    client: httpx.AsyncClient,
    settings: ProxySettings,
    method: str,
    upstream_url: str,
    headers: list[tuple[str, str]],
    content: bytes | None,
    expect_stream: bool,
) -> Response:
    """Send request to Basalt via the shared AsyncClient with SSE or JSON forwarding."""
    safe_url = _sanitize_url_for_log(upstream_url)
    try:
        upstream_req = client.build_request(
            method=method,
            url=upstream_url,
            headers=headers,
            content=content,
        )
        upstream_resp = await client.send(upstream_req, stream=True)
    except httpx.TimeoutException as exc:
        logger.error("Upstream request to %s timed out: %s", safe_url, exc)
        return _error_response(
            504,
            "Upstream Basalt request timed out.",
            error_type="upstream_timeout_error",
            code="upstream_timeout",
        )
    except httpx.ConnectError as exc:
        logger.error("Failed to connect to upstream Basalt at %s: %s", safe_url, exc)
        return _error_response(
            502,
            "Unable to connect to upstream Basalt server.",
            error_type="upstream_connection_error",
            code="upstream_unreachable",
        )
    except httpx.HTTPError as exc:
        logger.error("Upstream HTTP error calling %s: %s", safe_url, exc)
        return _error_response(
            502,
            "Upstream Basalt HTTP error.",
            error_type="upstream_http_error",
            code="upstream_http_error",
        )
    except Exception as exc:
        logger.error(
            "Unexpected error forwarding request to %s: %s\n%s",
            safe_url,
            exc,
            traceback.format_exc(),
        )
        return _error_response(
            502,
            "Unexpected proxy error while forwarding request to Basalt.",
            error_type="proxy_error",
            code="unexpected_proxy_error",
        )

    content_type = upstream_resp.headers.get("content-type", "").lower()
    is_sse = "text/event-stream" in content_type or (
        expect_stream and upstream_resp.status_code == 200
    )

    if is_sse:
        media_type = upstream_resp.headers.get("content-type", "text/event-stream")

        async def _stream_generator() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream_resp.aiter_bytes():
                    if chunk:
                        yield chunk
            except httpx.TimeoutException as exc:
                logger.error("Upstream SSE stream timed out (%s): %s", safe_url, exc)
            except httpx.HTTPError as exc:
                logger.error("Upstream SSE stream error (%s): %s", safe_url, exc)
            finally:
                await upstream_resp.aclose()

        stream_resp = StreamingResponse(
            _stream_generator(),
            status_code=upstream_resp.status_code,
            media_type=media_type,
        )
        _apply_downstream_headers(
            stream_resp,
            upstream_resp.headers,
            status_code=upstream_resp.status_code,
            streaming=True,
        )
        return stream_resp

    # Non-streaming response (or upstream error response) with bounded read
    try:
        body = await _read_bounded_upstream_body(upstream_resp, settings.max_response_body_bytes)
    except OverflowError as exc:
        logger.error("Upstream response from %s exceeded byte limit: %s", safe_url, exc)
        return _error_response(
            502,
            "Upstream Basalt response exceeded maximum allowed size.",
            error_type="upstream_response_too_large",
            code="upstream_response_too_large",
        )
    except httpx.TimeoutException as exc:
        logger.error("Timed out reading upstream response body (%s): %s", safe_url, exc)
        return _error_response(
            504,
            "Upstream Basalt response timed out.",
            error_type="upstream_timeout_error",
            code="upstream_read_timeout",
        )
    except httpx.HTTPError as exc:
        logger.error("Error reading upstream response body (%s): %s", safe_url, exc)
        return _error_response(
            502,
            "Failed reading upstream Basalt response.",
            error_type="upstream_http_error",
            code="upstream_read_error",
        )
    finally:
        await upstream_resp.aclose()

    resp = Response(
        content=body,
        status_code=upstream_resp.status_code,
        media_type=upstream_resp.headers.get("content-type"),
    )
    _apply_downstream_headers(
        resp,
        upstream_resp.headers,
        status_code=upstream_resp.status_code,
        streaming=False,
        body_length=len(body),
    )
    return resp


def _is_valid_model_id(model_id: str) -> bool:
    if not model_id or model_id.startswith("/") or model_id.endswith("/") or "//" in model_id:
        return False
    if not _SAFE_MODEL_ID_RE.match(model_id):
        return False
    segments = model_id.split("/")
    return all(seg not in {"", ".", ".."} for seg in segments)


def create_app(
    settings: ProxySettings | None = None,
    *,
    optimizer: ContextOptimizer | None = None,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Build the FastAPI proxy application with managed shared httpx lifespan."""
    resolved_settings = settings or ProxySettings.from_env()
    _configure_logging(resolved_settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        timeout = httpx.Timeout(
            connect=10.0,
            read=resolved_settings.request_timeout,
            write=30.0,
            pool=10.0,
        )
        limits = httpx.Limits(
            max_connections=100,
            max_keepalive_connections=20,
            keepalive_expiry=60.0,
        )
        client_kwargs: dict[str, Any] = {
            "timeout": timeout,
            "limits": limits,
            "follow_redirects": False,
            "trust_env": False,
        }
        if http_transport is not None:
            client_kwargs["transport"] = http_transport

        client = httpx.AsyncClient(**client_kwargs)
        opt = optimizer or ContextOptimizer(resolved_settings)
        context_source = "env_fallback"

        if resolved_settings.auto_detect_context:
            detected = await _detect_basalt_context_window(client, resolved_settings)
            if detected is not None:
                opt.update_max_context_tokens(detected)
                context_source = "auto_detected"

        app.state.settings = resolved_settings
        app.state.http_client = client
        app.state.optimizer = opt
        app.state.context_source = context_source
        app.state.opt_semaphore = asyncio.Semaphore(resolved_settings.max_concurrent_optimizations)

        logger.info(
            "Basalt proxy started: upstream=%s max_context_tokens=%d (%s) "
            "tokenizer=%s pruning=%s soft=%.2f hard=%.2f target=%.2f mode=%s",
            _sanitize_url_for_log(resolved_settings.basalt_upstream_url),
            opt.max_context_tokens,
            context_source,
            opt.token_counter.backend_name,
            resolved_settings.enable_pruning,
            resolved_settings.soft_trigger_ratio,
            resolved_settings.hard_trigger_ratio,
            resolved_settings.target_ratio,
            resolved_settings.compaction_mode.value,
        )

        try:
            yield
        finally:
            await client.aclose()
            logger.info("Basalt proxy shut down cleanly; closed upstream connection pool.")

    app = FastAPI(
        title="Basalt Context-Optimization Proxy",
        version="1.0.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    async def _handle_completion_endpoint(request: Request, endpoint_path: str) -> Response:
        started = time.perf_counter()
        active_settings: ProxySettings = request.app.state.settings
        client: httpx.AsyncClient = request.app.state.http_client
        opt: ContextOptimizer = request.app.state.optimizer
        opt_sem: asyncio.Semaphore = request.app.state.opt_semaphore

        # Reject compressed JSON request bodies rather than creating framing mismatches
        content_encoding = request.headers.get("content-encoding", "").strip().lower()
        if content_encoding and content_encoding != "identity":
            return _error_response(
                415,
                "Compressed request bodies are not supported on JSON completion endpoints.",
                error_type="invalid_request_error",
                code="unsupported_content_encoding",
            )

        # 1. Read bounded body and parse JSON off the event loop with depth guard
        try:
            raw_body = await _read_bounded_body(request, active_settings.max_request_body_bytes)
        except OverflowError as exc:
            return _error_response(
                413,
                str(exc),
                error_type="invalid_request_error",
                code="payload_too_large",
            )

        try:
            payload = await asyncio.to_thread(
                _parse_json_object_bounded, raw_body, active_settings.max_json_depth
            )
        except _JsonDepthExceededError as exc:
            return _error_response(
                400,
                str(exc),
                error_type="invalid_request_error",
                code="json_too_deep",
            )
        except Exception as exc:
            return _error_response(
                400,
                f"Invalid JSON request body: {exc}",
                error_type="invalid_request_error",
                code="invalid_json",
            )

        is_stream = bool(payload.get("stream", False))

        # 2. Run bounded, non-blocking optimization (with defense-in-depth fail-open)
        forward_body = raw_body
        metrics: OptimizationMetrics | None = None
        try:
            async with opt_sem:
                result = await opt.optimize(payload)
            metrics = result.metrics
            if result.metrics.modified and not result.metrics.fail_open:
                forward_body = await asyncio.to_thread(_serialize_json_compact, result.payload)
        except Exception as exc:
            logger.error(
                "Unhandled optimizer wrapper exception; failing open with original payload: %s\n%s",
                exc,
                traceback.format_exc(),
            )
            forward_body = raw_body
            metrics = OptimizationMetrics(
                original_tokens=0,
                compacted_tokens=0,
                max_context_tokens=opt.max_context_tokens,
                fill_ratio_before=0.0,
                fill_ratio_after=0.0,
                compaction_tier="none",
                tokens_saved=0,
                pct_saved=0.0,
                pruned=False,
                modified=False,
                fail_open=True,
                overhead_ms=round((time.perf_counter() - started) * 1000.0, 3),
                error=str(exc),
            )

        # Drop references to intermediate Python dicts before awaiting upstream I/O
        payload = {}
        raw_body = b""

        proxy_overhead_ms = (time.perf_counter() - started) * 1000.0
        _log_request_metrics(
            endpoint=endpoint_path,
            stream=is_stream,
            metrics=metrics,
            total_proxy_overhead_ms=proxy_overhead_ms,
        )

        # 3. Build headers with recalculated Content-Length and forward to Basalt
        query = f"?{request.url.query}" if request.url.query else ""
        upstream_url = f"{active_settings.basalt_upstream_url}{endpoint_path}{query}"
        upstream_headers = _build_upstream_headers(
            request,
            body_length=len(forward_body),
            force_json_content_type=True,
            disable_upstream_compression=is_stream,
            strip_content_encoding=True,
        )

        return await _forward_to_upstream(
            client=client,
            settings=active_settings,
            method="POST",
            upstream_url=upstream_url,
            headers=upstream_headers,
            content=forward_body,
            expect_stream=is_stream,
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await _handle_completion_endpoint(request, "/v1/chat/completions")

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await _handle_completion_endpoint(request, "/v1/completions")

    @app.get("/v1/models")
    async def list_models(request: Request) -> Response:
        active_settings: ProxySettings = request.app.state.settings
        client: httpx.AsyncClient = request.app.state.http_client
        query = f"?{request.url.query}" if request.url.query else ""
        upstream_url = f"{active_settings.basalt_upstream_url}/v1/models{query}"
        headers = _build_upstream_headers(request)
        return await _forward_to_upstream(
            client=client,
            settings=active_settings,
            method="GET",
            upstream_url=upstream_url,
            headers=headers,
            content=None,
            expect_stream=False,
        )

    @app.get("/v1/models/{model_id:path}")
    async def retrieve_model(model_id: str, request: Request) -> Response:
        if not _is_valid_model_id(model_id):
            return _error_response(
                400,
                "Invalid model identifier.",
                error_type="invalid_request_error",
                code="invalid_model_id",
            )
        active_settings: ProxySettings = request.app.state.settings
        client: httpx.AsyncClient = request.app.state.http_client
        safe_id = quote(model_id, safe="/:@-._")
        query = f"?{request.url.query}" if request.url.query else ""
        upstream_url = f"{active_settings.basalt_upstream_url}/v1/models/{safe_id}{query}"
        headers = _build_upstream_headers(request)
        return await _forward_to_upstream(
            client=client,
            settings=active_settings,
            method="GET",
            upstream_url=upstream_url,
            headers=headers,
            content=None,
            expect_stream=False,
        )

    @app.api_route("/health", methods=["GET", "HEAD"])
    async def basalt_health(request: Request) -> Response:
        """Pass /health directly through to Basalt."""
        active_settings: ProxySettings = request.app.state.settings
        client: httpx.AsyncClient = request.app.state.http_client
        query = f"?{request.url.query}" if request.url.query else ""
        upstream_url = f"{active_settings.basalt_upstream_url}/health{query}"
        headers = _build_upstream_headers(request)
        return await _forward_to_upstream(
            client=client,
            settings=active_settings,
            method=request.method,
            upstream_url=upstream_url,
            headers=headers,
            content=None,
            expect_stream=False,
        )

    @app.get("/proxy/health")
    async def proxy_health() -> JSONResponse:
        """Minimal local sidecar liveness endpoint for Docker HEALTHCHECK."""
        return JSONResponse(status_code=200, content={"status": "ok"})

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    cfg = ProxySettings.from_env()
    uvicorn.run(
        "main:app",
        host=cfg.proxy_host,
        port=cfg.proxy_port,
        log_level=cfg.log_level.lower(),
        limit_concurrency=100,
        server_header=False,
    )
