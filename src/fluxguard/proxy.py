import codecs
import json
import time
import uuid
from collections.abc import AsyncIterator
from functools import lru_cache
from typing import Annotated, Any

import httpx
import structlog
import tiktoken
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from fluxguard.circuit_breaker import CircuitBreaker, CircuitState, RouteDecision
from fluxguard.config import Settings, get_settings
from fluxguard.metrics import (
    observe_upstream_latency,
    record_circuit_state,
    record_redactions,
    record_request,
    record_tokens,
)
from fluxguard.rate_limiter import RateLimiter
from fluxguard.scrubber import scrub_messages
from fluxguard.semantic_cache import CacheEntry, SemanticCache, build_canonical_prompt

logger: structlog.stdlib.BoundLogger = structlog.get_logger("fluxguard.proxy")

router = APIRouter(tags=["proxy"])

HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "host",
        "content-length",
        "connection",
        "keep-alive",
        "transfer-encoding",
        "te",
        "trailers",
        "upgrade",
        "x-api-key",
        "x-fluxguard-policy",
        "x-fluxguard-cache-bypass",
    }
)


@lru_cache(maxsize=8)
def _get_encoding_by_name(encoding_name: str) -> tiktoken.Encoding:
    return tiktoken.get_encoding(encoding_name)


@lru_cache(maxsize=64)
def resolve_encoding(model: str) -> tiktoken.Encoding:
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        normalized = model.lower()
        if "gpt-4o" in normalized or normalized.startswith(("o1", "o3", "o4")):
            return _get_encoding_by_name("o200k_base")
        return _get_encoding_by_name("cl100k_base")


def count_text_tokens(text: str, model: str) -> int:
    if not text:
        return 0
    encoding = resolve_encoding(model)
    return len(encoding.encode(text))


def _count_content_tokens(content: Any, encoding: tiktoken.Encoding) -> int:
    if isinstance(content, str):
        return len(encoding.encode(content))
    if isinstance(content, list):
        total = 0
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text_value = part.get("text")
                if isinstance(text_value, str):
                    total += len(encoding.encode(text_value))
        return total
    return 0


def count_prompt_tokens(messages: list[dict[str, Any]], model: str) -> int:
    if not messages:
        return 0
    encoding = resolve_encoding(model)
    total = 0
    for message in messages:
        if not isinstance(message, dict):
            continue
        total += 3
        role = message.get("role")
        if isinstance(role, str):
            total += len(encoding.encode(role))
        total += _count_content_tokens(message.get("content"), encoding)
        name = message.get("name")
        if isinstance(name, str):
            total += len(encoding.encode(name)) + 1
    total += 3
    return total


def _extract_completion_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return ""
    parts: list[str] = []
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str):
                parts.append(content)
        text = choice.get("text")
        if isinstance(text, str):
            parts.append(text)
    return "".join(parts)


def _extract_sse_delta_text(line: str) -> str:
    stripped = line.strip()
    if not stripped.startswith("data:"):
        return ""
    data_str = stripped[5:].strip()
    if not data_str or data_str == "[DONE]":
        return ""
    try:
        event = json.loads(data_str)
    except json.JSONDecodeError:
        return ""
    if not isinstance(event, dict):
        return ""
    choices = event.get("choices")
    if not isinstance(choices, list):
        return ""
    parts: list[str] = []
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if isinstance(delta, dict):
            content = delta.get("content")
            if isinstance(content, str):
                parts.append(content)
    return "".join(parts)


def _split_cached_token_chunks(text: str, model: str) -> list[str]:
    if not text:
        return []
    encoding = resolve_encoding(model)
    token_ids = encoding.encode(text)
    chunks: list[str] = []
    pending_bytes = b""
    for token_id in token_ids:
        pending_bytes += encoding.decode_single_token_bytes(token_id)
        try:
            decoded = pending_bytes.decode("utf-8")
        except UnicodeDecodeError:
            continue
        chunks.append(decoded)
        pending_bytes = b""
    if pending_bytes:
        chunks.append(pending_bytes.decode("utf-8", errors="replace"))
    return chunks


def _build_forward_headers(request: Request) -> dict[str, str]:
    headers: dict[str, str] = {}
    for key, value in request.headers.items():
        if key.lower() not in HOP_BY_HOP_HEADERS:
            headers[key] = value
    return headers


def _fluxguard_headers(
    prompt_tokens: int,
    completion_tokens: int,
    latency_ms: float,
    redacted_count: int,
    remaining_tokens: int,
    cache_status: str,
    circuit_state: CircuitState,
    fallback_model: str | None = None,
) -> dict[str, str]:
    headers = {
        "X-FluxGuard-Prompt-Tokens": str(prompt_tokens),
        "X-FluxGuard-Completion-Tokens": str(completion_tokens),
        "X-FluxGuard-Latency-Ms": f"{latency_ms:.2f}",
        "X-FluxGuard-Redacted-Count": str(redacted_count),
        "X-RateLimit-Remaining-Tokens": str(remaining_tokens),
        "X-FluxGuard-Cache": cache_status,
        "X-FluxGuard-Circuit-State": circuit_state.value,
    }
    if fallback_model:
        headers["X-FluxGuard-Fallback-Model"] = fallback_model
    return headers


def get_http_client(request: Request) -> httpx.AsyncClient:
    client = getattr(request.app.state, "http_client", None)
    if not isinstance(client, httpx.AsyncClient):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gateway HTTP client pool is not initialized",
        )
    return client


def get_app_settings(request: Request) -> Settings:
    settings = getattr(request.app.state, "settings", None)
    if isinstance(settings, Settings):
        return settings
    return get_settings()


def get_rate_limiter(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> RateLimiter:
    limiter = getattr(request.app.state, "rate_limiter", None)
    if isinstance(limiter, RateLimiter):
        return limiter
    fallback_limiter = RateLimiter(
        redis_client=None,
        rpm_limit=settings.DEFAULT_RPM_LIMIT,
        tpm_limit=settings.DEFAULT_TPM_LIMIT,
        key_prefix=settings.RATE_LIMIT_KEY_PREFIX,
    )
    request.app.state.rate_limiter = fallback_limiter
    return fallback_limiter


def get_semantic_cache(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> SemanticCache:
    cache = getattr(request.app.state, "semantic_cache", None)
    if isinstance(cache, SemanticCache):
        return cache
    fallback_cache = SemanticCache(
        dsn=None,
        similarity_threshold=settings.SEMANTIC_CACHE_THRESHOLD,
    )
    request.app.state.semantic_cache = fallback_cache
    return fallback_cache


def get_circuit_breaker(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> CircuitBreaker:
    breaker = getattr(request.app.state, "circuit_breaker", None)
    if isinstance(breaker, CircuitBreaker):
        return breaker
    fallback_breaker = CircuitBreaker(
        failure_threshold=settings.CIRCUIT_FAILURE_THRESHOLD,
        window_seconds=settings.CIRCUIT_WINDOW_SECONDS,
        recovery_seconds=settings.CIRCUIT_RECOVERY_SECONDS,
        fallback_models=settings.CIRCUIT_FALLBACK_MODELS,
    )
    request.app.state.circuit_breaker = fallback_breaker
    return fallback_breaker


@router.get("/health")
async def health_check(
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": "ok",
            "service": "fluxguard",
            "upstream_base_url": settings.UPSTREAM_BASE_URL,
        },
    )


def _is_cache_eligible(
    request: Request,
    payload: dict[str, Any],
    settings: Settings,
) -> bool:
    bypass_raw = request.headers.get("X-FluxGuard-Cache-Bypass", "").strip().lower()
    if bypass_raw not in ("", "0", "false", "no"):
        return False
    raw_temp = payload.get("temperature")
    if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)):
        return False
    return float(raw_temp) <= settings.SEMANTIC_CACHE_MAX_TEMPERATURE


async def _serve_cache_hit(
    request: Request,
    cache_entry: CacheEntry,
    model: str,
    stream: bool,
    prompt_tokens: int,
    redacted_count: int,
    remaining_tokens: int,
    circuit_state: CircuitState,
    start_time: float,
) -> Response:
    completion_text = _extract_completion_text(cache_entry.response_payload)
    completion_tokens = count_text_tokens(completion_text, model)
    latency_ms = (time.perf_counter() - start_time) * 1000.0

    request.state.prompt_tokens = prompt_tokens
    request.state.completion_tokens = completion_tokens
    request.state.latency_ms = latency_ms

    record_request(
        tenant=cache_entry.tenant_id,
        model=model,
        cache_status="HIT",
        http_status=status.HTTP_200_OK,
    )
    record_tokens(
        tenant=cache_entry.tenant_id,
        model=model,
        saved_tokens=prompt_tokens + completion_tokens,
    )
    record_circuit_state(upstream_route=model, state=circuit_state)

    logger.info(
        "semantic_cache_hit",
        tenant_id=cache_entry.tenant_id,
        model=model,
        stream=stream,
        similarity=round(cache_entry.similarity, 4),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=round(latency_ms, 2),
    )

    if not stream:
        headers = _fluxguard_headers(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            redacted_count=redacted_count,
            remaining_tokens=remaining_tokens,
            cache_status="HIT",
            circuit_state=circuit_state,
        )
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=cache_entry.response_payload,
            headers=headers,
        )

    completion_id = str(cache_entry.response_payload.get("id") or f"chatcmpl-{uuid.uuid4().hex[:24]}")
    created = int(cache_entry.response_payload.get("created") or time.time())
    chunks = _split_cached_token_chunks(completion_text, model)

    async def cached_sse_stream() -> AsyncIterator[bytes]:
        role_event = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(role_event, separators=(',', ':'))}\n\n".encode()

        for token_chunk in chunks:
            content_event = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": token_chunk},
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(content_event, separators=(',', ':'))}\n\n".encode()

        stop_event = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }
            ],
        }
        yield f"data: {json.dumps(stop_event, separators=(',', ':'))}\n\n".encode()
        yield b"data: [DONE]\n\n"

    stream_headers = {
        **_fluxguard_headers(
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            latency_ms=latency_ms,
            redacted_count=redacted_count,
            remaining_tokens=remaining_tokens,
            cache_status="HIT",
            circuit_state=circuit_state,
        ),
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(
        cached_sse_stream(),
        status_code=status.HTTP_200_OK,
        media_type="text/event-stream",
        headers=stream_headers,
    )


@router.post("/v1/chat/completions", response_model=None)
async def proxy_chat_completions(
    request: Request,
    http_client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    rate_limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
    semantic_cache: Annotated[SemanticCache, Depends(get_semantic_cache)],
    circuit_breaker: Annotated[CircuitBreaker, Depends(get_circuit_breaker)],
) -> Response:
    raw_body = await request.body()
    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON request body",
        ) from exc

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body must be a JSON object",
        )

    model = str(payload.get("model") or "gpt-4o-mini")
    raw_messages = payload.get("messages")
    messages: list[dict[str, Any]] = raw_messages if isinstance(raw_messages, list) else []
    stream = bool(payload.get("stream", False))

    api_key = request.headers.get("X-API-Key", "anonymous")
    scrubbed_messages, scrub_result = scrub_messages(messages)
    if scrub_result.categories:
        record_redactions(scrub_result.categories)
    policy = request.headers.get("X-FluxGuard-Policy", "").strip().lower()
    if policy == "strict" and scrub_result.secret_count > 0:
        record_request(
            tenant=api_key,
            model=model,
            cache_status="BYPASS",
            http_status=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )
        logger.warning(
            "strict_policy_rejected",
            secret_count=scrub_result.secret_count,
            redacted_count=scrub_result.redacted_count,
            categories=scrub_result.categories,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={
                "error": {
                    "message": "Request blocked by strict security policy: secret detected",
                    "type": "policy_violation",
                    "code": 422,
                    "categories": scrub_result.categories,
                }
            },
            headers={"X-FluxGuard-Redacted-Count": str(scrub_result.redacted_count)},
        )

    payload_modified = False
    if scrub_result.redacted_count > 0:
        payload["messages"] = scrubbed_messages
        payload_modified = True

    prompt_tokens = count_prompt_tokens(scrubbed_messages, model)
    raw_max_tokens = payload.get("max_tokens")
    if isinstance(raw_max_tokens, int) and not isinstance(raw_max_tokens, bool) and raw_max_tokens > 0:
        reserved_completion_tokens = raw_max_tokens
    else:
        reserved_completion_tokens = settings.DEFAULT_COMPLETION_RESERVATION

    reserved_total_tokens = prompt_tokens + reserved_completion_tokens
    reservation = await rate_limiter.reserve(
        api_key=api_key,
        tokens=reserved_total_tokens,
    )
    if not reservation.allowed:
        record_request(
            tenant=api_key,
            model=model,
            cache_status="BYPASS",
            http_status=status.HTTP_429_TOO_MANY_REQUESTS,
        )
        logger.warning(
            "rate_limit_exceeded",
            api_key=api_key,
            prompt_tokens=prompt_tokens,
            reserved_completion_tokens=reserved_completion_tokens,
            remaining_tokens=reservation.remaining_tokens,
            retry_after=reservation.retry_after,
        )
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={
                "error": {
                    "message": "Rate limit exceeded",
                    "type": "rate_limit_exceeded",
                    "code": 429,
                }
            },
            headers={
                "Retry-After": str(reservation.retry_after),
                "X-RateLimit-Remaining-Tokens": str(reservation.remaining_tokens),
                "X-FluxGuard-Redacted-Count": str(scrub_result.redacted_count),
            },
        )

    start_time = time.perf_counter()
    cache_eligible = _is_cache_eligible(request, payload, settings)
    canonical_prompt = build_canonical_prompt(scrubbed_messages) if cache_eligible else ""
    cache_status = "MISS" if cache_eligible else "BYPASS"

    if cache_eligible:
        cache_entry = await semantic_cache.lookup(
            tenant_id=api_key,
            model_name=model,
            prompt_text=canonical_prompt,
        )
        if cache_entry is not None:
            refunded = await rate_limiter.reconcile(
                api_key=api_key,
                reserved_completion_tokens=reserved_total_tokens,
                actual_completion_tokens=0,
            )
            current_circuit_state = await circuit_breaker.get_state(model)
            return await _serve_cache_hit(
                request=request,
                cache_entry=cache_entry,
                model=model,
                stream=stream,
                prompt_tokens=prompt_tokens,
                redacted_count=scrub_result.redacted_count,
                remaining_tokens=refunded.remaining_tokens,
                circuit_state=current_circuit_state,
                start_time=start_time,
            )

    route_decision: RouteDecision = await circuit_breaker.acquire(model)
    if not route_decision.allowed:
        refunded = await rate_limiter.reconcile(
            api_key=api_key,
            reserved_completion_tokens=reserved_total_tokens,
            actual_completion_tokens=0,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        record_circuit_state(upstream_route=model, state=route_decision.state)
        record_request(
            tenant=api_key,
            model=model,
            cache_status=cache_status,
            http_status=status.HTTP_503_SERVICE_UNAVAILABLE,
        )
        logger.warning(
            "circuit_breaker_short_circuit",
            model=model,
            circuit_state=route_decision.state.value,
            latency_ms=round(latency_ms, 2),
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "error": {
                    "message": f"Circuit breaker is {route_decision.state.value} for model {model}",
                    "type": "circuit_open",
                    "code": 503,
                }
            },
            headers=_fluxguard_headers(
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                latency_ms=latency_ms,
                redacted_count=scrub_result.redacted_count,
                remaining_tokens=refunded.remaining_tokens,
                cache_status=cache_status,
                circuit_state=route_decision.state,
            ),
        )

    if route_decision.rerouted:
        payload["model"] = route_decision.effective_model
        payload_modified = True

    forward_body = (
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if payload_modified
        else raw_body
    )

    upstream_url = f"{settings.UPSTREAM_BASE_URL.rstrip('/')}/v1/chat/completions"
    forward_headers = _build_forward_headers(request)
    query_params = dict(request.query_params)

    if stream:
        return await _handle_streaming_proxy(
            request=request,
            http_client=http_client,
            rate_limiter=rate_limiter,
            semantic_cache=semantic_cache,
            circuit_breaker=circuit_breaker,
            route_decision=route_decision,
            api_key=api_key,
            upstream_url=upstream_url,
            raw_body=forward_body,
            forward_headers=forward_headers,
            query_params=query_params,
            model=model,
            canonical_prompt=canonical_prompt,
            cache_eligible=cache_eligible and not route_decision.rerouted,
            cache_status=cache_status,
            prompt_tokens=prompt_tokens,
            reserved_completion_tokens=reserved_completion_tokens,
            remaining_tokens=reservation.remaining_tokens,
            redacted_count=scrub_result.redacted_count,
            start_time=start_time,
        )

    return await _handle_standard_proxy(
        request=request,
        http_client=http_client,
        rate_limiter=rate_limiter,
        semantic_cache=semantic_cache,
        circuit_breaker=circuit_breaker,
        route_decision=route_decision,
        api_key=api_key,
        upstream_url=upstream_url,
        raw_body=forward_body,
        forward_headers=forward_headers,
        query_params=query_params,
        model=model,
        canonical_prompt=canonical_prompt,
        cache_eligible=cache_eligible and not route_decision.rerouted,
        cache_status=cache_status,
        prompt_tokens=prompt_tokens,
        reserved_completion_tokens=reserved_completion_tokens,
        remaining_tokens=reservation.remaining_tokens,
        redacted_count=scrub_result.redacted_count,
        start_time=start_time,
    )


async def _handle_standard_proxy(
    request: Request,
    http_client: httpx.AsyncClient,
    rate_limiter: RateLimiter,
    semantic_cache: SemanticCache,
    circuit_breaker: CircuitBreaker,
    route_decision: RouteDecision,
    api_key: str,
    upstream_url: str,
    raw_body: bytes,
    forward_headers: dict[str, str],
    query_params: dict[str, str],
    model: str,
    canonical_prompt: str,
    cache_eligible: bool,
    cache_status: str,
    prompt_tokens: int,
    reserved_completion_tokens: int,
    remaining_tokens: int,
    redacted_count: int,
    start_time: float,
) -> Response:
    try:
        upstream_response = await http_client.post(
            upstream_url,
            content=raw_body,
            headers=forward_headers,
            params=query_params,
        )
    except httpx.HTTPError as exc:
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        new_circuit_state = await circuit_breaker.record_failure(route_decision.effective_model)
        reported_err_state = route_decision.state if route_decision.rerouted else new_circuit_state
        observe_upstream_latency(latency_ms / 1000.0)
        record_circuit_state(upstream_route=route_decision.effective_model, state=reported_err_state)
        record_request(
            tenant=api_key,
            model=route_decision.effective_model,
            cache_status=cache_status,
            http_status=status.HTTP_502_BAD_GATEWAY,
        )
        reconciled = await rate_limiter.reconcile(
            api_key=api_key,
            reserved_completion_tokens=reserved_completion_tokens,
            actual_completion_tokens=0,
        )
        logger.error("upstream_request_failed", error=str(exc), upstream_url=upstream_url)
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={"error": {"message": f"Upstream request failed: {exc}", "type": "bad_gateway"}},
            headers=_fluxguard_headers(
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                latency_ms=latency_ms,
                redacted_count=redacted_count,
                remaining_tokens=reconciled.remaining_tokens,
                cache_status=cache_status,
                circuit_state=route_decision.state if route_decision.rerouted else new_circuit_state,
                fallback_model=route_decision.effective_model if route_decision.rerouted else None,
            ),
        )

    latency_ms = (time.perf_counter() - start_time) * 1000.0
    if upstream_response.status_code >= 500:
        reported_circuit_state = await circuit_breaker.record_failure(route_decision.effective_model)
    elif upstream_response.status_code < 400:
        reported_circuit_state = await circuit_breaker.record_success(route_decision.effective_model)
    else:
        reported_circuit_state = await circuit_breaker.get_state(route_decision.effective_model)

    if route_decision.rerouted:
        reported_circuit_state = route_decision.state

    completion_tokens = 0
    response_json: dict[str, Any] | None = None
    if upstream_response.status_code < 400:
        try:
            parsed = upstream_response.json()
            if isinstance(parsed, dict):
                response_json = parsed
                completion_text = _extract_completion_text(parsed)
                completion_tokens = count_text_tokens(completion_text, model)
        except json.JSONDecodeError:
            completion_tokens = 0

    reconciled = await rate_limiter.reconcile(
        api_key=api_key,
        reserved_completion_tokens=reserved_completion_tokens,
        actual_completion_tokens=completion_tokens,
    )
    final_remaining = reconciled.remaining_tokens if reconciled.remaining_tokens >= 0 else remaining_tokens

    request.state.prompt_tokens = prompt_tokens
    request.state.completion_tokens = completion_tokens
    request.state.latency_ms = latency_ms

    observe_upstream_latency(latency_ms / 1000.0)
    record_circuit_state(
        upstream_route=route_decision.effective_model,
        state=reported_circuit_state,
    )
    record_request(
        tenant=api_key,
        model=route_decision.effective_model,
        cache_status=cache_status,
        http_status=upstream_response.status_code,
    )
    if upstream_response.status_code < 400:
        record_tokens(
            tenant=api_key,
            model=route_decision.effective_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    logger.info(
        "chat_completion",
        model=model,
        effective_model=route_decision.effective_model,
        stream=False,
        status_code=upstream_response.status_code,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        redacted_count=redacted_count,
        remaining_tokens=final_remaining,
        cache_status=cache_status,
        circuit_state=reported_circuit_state.value,
        latency_ms=round(latency_ms, 2),
    )

    background_task: BackgroundTask | None = None
    if cache_eligible and response_json is not None and upstream_response.status_code == 200:
        background_task = BackgroundTask(
            semantic_cache.store,
            tenant_id=api_key,
            model_name=model,
            prompt_text=canonical_prompt,
            response_payload=response_json,
            token_count_saved=prompt_tokens + completion_tokens,
        )

    response_headers = _fluxguard_headers(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        redacted_count=redacted_count,
        remaining_tokens=final_remaining,
        cache_status=cache_status,
        circuit_state=reported_circuit_state,
        fallback_model=route_decision.effective_model if route_decision.rerouted else None,
    )
    return Response(
        content=upstream_response.content,
        status_code=upstream_response.status_code,
        media_type=upstream_response.headers.get("content-type", "application/json"),
        headers=response_headers,
        background=background_task,
    )


async def _handle_streaming_proxy(
    request: Request,
    http_client: httpx.AsyncClient,
    rate_limiter: RateLimiter,
    semantic_cache: SemanticCache,
    circuit_breaker: CircuitBreaker,
    route_decision: RouteDecision,
    api_key: str,
    upstream_url: str,
    raw_body: bytes,
    forward_headers: dict[str, str],
    query_params: dict[str, str],
    model: str,
    canonical_prompt: str,
    cache_eligible: bool,
    cache_status: str,
    prompt_tokens: int,
    reserved_completion_tokens: int,
    remaining_tokens: int,
    redacted_count: int,
    start_time: float,
) -> Response:
    upstream_cm = http_client.stream(
        "POST",
        upstream_url,
        content=raw_body,
        headers=forward_headers,
        params=query_params,
    )
    try:
        upstream_response = await upstream_cm.__aenter__()
    except httpx.HTTPError as exc:
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        new_circuit_state = await circuit_breaker.record_failure(route_decision.effective_model)
        reported_err_state = route_decision.state if route_decision.rerouted else new_circuit_state
        observe_upstream_latency(latency_ms / 1000.0)
        record_circuit_state(upstream_route=route_decision.effective_model, state=reported_err_state)
        record_request(
            tenant=api_key,
            model=route_decision.effective_model,
            cache_status=cache_status,
            http_status=status.HTTP_502_BAD_GATEWAY,
        )
        reconciled = await rate_limiter.reconcile(
            api_key=api_key,
            reserved_completion_tokens=reserved_completion_tokens,
            actual_completion_tokens=0,
        )
        logger.error("upstream_stream_failed", error=str(exc), upstream_url=upstream_url)
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={"error": {"message": f"Upstream stream failed: {exc}", "type": "bad_gateway"}},
            headers=_fluxguard_headers(
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                latency_ms=latency_ms,
                redacted_count=redacted_count,
                remaining_tokens=reconciled.remaining_tokens,
                cache_status=cache_status,
                circuit_state=route_decision.state if route_decision.rerouted else new_circuit_state,
                fallback_model=route_decision.effective_model if route_decision.rerouted else None,
            ),
        )

    if upstream_response.status_code >= 400:
        try:
            error_body = await upstream_response.aread()
        finally:
            await upstream_cm.__aexit__(None, None, None)
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        if upstream_response.status_code >= 500:
            reported_state = await circuit_breaker.record_failure(route_decision.effective_model)
        else:
            reported_state = await circuit_breaker.get_state(route_decision.effective_model)
        if route_decision.rerouted:
            reported_state = route_decision.state
        reconciled = await rate_limiter.reconcile(
            api_key=api_key,
            reserved_completion_tokens=reserved_completion_tokens,
            actual_completion_tokens=0,
        )
        request.state.prompt_tokens = prompt_tokens
        request.state.completion_tokens = 0
        request.state.latency_ms = latency_ms
        observe_upstream_latency(latency_ms / 1000.0)
        record_circuit_state(upstream_route=route_decision.effective_model, state=reported_state)
        record_request(
            tenant=api_key,
            model=route_decision.effective_model,
            cache_status=cache_status,
            http_status=upstream_response.status_code,
        )
        return Response(
            content=error_body,
            status_code=upstream_response.status_code,
            media_type=upstream_response.headers.get("content-type", "application/json"),
            headers=_fluxguard_headers(
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                latency_ms=latency_ms,
                redacted_count=redacted_count,
                remaining_tokens=reconciled.remaining_tokens,
                cache_status=cache_status,
                circuit_state=reported_state,
                fallback_model=route_decision.effective_model if route_decision.rerouted else None,
            ),
        )

    ttfb_ms = (time.perf_counter() - start_time) * 1000.0
    encoding = resolve_encoding(model)
    assembled_parts: list[str] = []
    cache_store_state: dict[str, Any] = {}

    async def stream_sse() -> AsyncIterator[bytes]:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        line_buffer = ""
        completion_tokens = 0
        stream_errored = False
        try:
            async for chunk in upstream_response.aiter_bytes():
                decoded = decoder.decode(chunk, final=False)
                if decoded:
                    line_buffer += decoded
                    while "\n" in line_buffer:
                        line, line_buffer = line_buffer.split("\n", 1)
                        delta_text = _extract_sse_delta_text(line)
                        if delta_text:
                            completion_tokens += len(encoding.encode(delta_text))
                            if cache_eligible:
                                assembled_parts.append(delta_text)
                yield chunk
        except httpx.HTTPError:
            stream_errored = True
            await circuit_breaker.record_failure(route_decision.effective_model)
            raise
        finally:
            tail = decoder.decode(b"", final=True)
            if tail:
                line_buffer += tail
            if line_buffer:
                delta_text = _extract_sse_delta_text(line_buffer)
                if delta_text:
                    completion_tokens += len(encoding.encode(delta_text))
                    if cache_eligible:
                        assembled_parts.append(delta_text)
            if not stream_errored:
                final_stream_state = await circuit_breaker.record_success(
                    route_decision.effective_model
                )
            else:
                final_stream_state = await circuit_breaker.get_state(
                    route_decision.effective_model
                )
            if route_decision.rerouted:
                final_stream_state = route_decision.state
            reconciled = await rate_limiter.reconcile(
                api_key=api_key,
                reserved_completion_tokens=reserved_completion_tokens,
                actual_completion_tokens=completion_tokens,
            )
            total_latency_ms = (time.perf_counter() - start_time) * 1000.0
            observe_upstream_latency(total_latency_ms / 1000.0)
            record_circuit_state(
                upstream_route=route_decision.effective_model,
                state=final_stream_state,
            )
            record_request(
                tenant=api_key,
                model=route_decision.effective_model,
                cache_status=cache_status,
                http_status=(
                    status.HTTP_502_BAD_GATEWAY
                    if stream_errored
                    else upstream_response.status_code
                ),
            )
            if not stream_errored:
                record_tokens(
                    tenant=api_key,
                    model=route_decision.effective_model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
            request.state.prompt_tokens = prompt_tokens
            request.state.completion_tokens = completion_tokens
            request.state.latency_ms = total_latency_ms
            request.state.remaining_tokens = reconciled.remaining_tokens
            if cache_eligible and not stream_errored and assembled_parts:
                cache_store_state["payload"] = {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "".join(assembled_parts),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                }
                cache_store_state["tokens_saved"] = prompt_tokens + completion_tokens
            logger.info(
                "chat_completion_stream",
                model=model,
                effective_model=route_decision.effective_model,
                stream=True,
                status_code=upstream_response.status_code,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                redacted_count=redacted_count,
                remaining_tokens=reconciled.remaining_tokens,
                cache_status=cache_status,
                latency_ms=round(total_latency_ms, 2),
                ttfb_ms=round(ttfb_ms, 2),
            )
            await upstream_cm.__aexit__(None, None, None)

    async def store_stream_cache() -> None:
        cached_payload = cache_store_state.get("payload")
        if isinstance(cached_payload, dict):
            await semantic_cache.store(
                tenant_id=api_key,
                model_name=model,
                prompt_text=canonical_prompt,
                response_payload=cached_payload,
                token_count_saved=int(cache_store_state.get("tokens_saved", 0)),
            )

    stream_headers = {
        **_fluxguard_headers(
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            latency_ms=ttfb_ms,
            redacted_count=redacted_count,
            remaining_tokens=remaining_tokens,
            cache_status=cache_status,
            circuit_state=route_decision.state,
            fallback_model=route_decision.effective_model if route_decision.rerouted else None,
        ),
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(
        stream_sse(),
        status_code=upstream_response.status_code,
        media_type=upstream_response.headers.get("content-type", "text/event-stream"),
        headers=stream_headers,
        background=BackgroundTask(store_stream_cache) if cache_eligible else None,
    )
