import asyncio
import json
import random
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Header, Query, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict

from fluxguard.proxy import count_prompt_tokens, count_text_tokens, resolve_encoding

router = APIRouter(prefix="/mock", tags=["mock-upstream"])


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "gpt-4o-mini"
    messages: list[ChatMessage]
    stream: bool = False
    max_tokens: int | None = None
    temperature: float | None = None
    latency_ms: float | None = None


def _extract_last_user_text(messages: list[ChatMessage]) -> str:
    for message in reversed(messages):
        if message.role != "user":
            continue
        if isinstance(message.content, str) and message.content.strip():
            return message.content.strip()
        if isinstance(message.content, list):
            parts = [
                str(part["text"]).strip()
                for part in message.content
                if isinstance(part, dict) and part.get("type") == "text" and part.get("text")
            ]
            if parts:
                return " ".join(parts)
    return "empty prompt"


def _build_response_text(payload: ChatCompletionRequest) -> str:
    user_text = _extract_last_user_text(payload.messages)
    snippet = user_text[:80]
    return (
        f"FluxGuard mock response from {payload.model}: "
        f"acknowledged input ({snippet}). Telemetry and token accounting verified."
    )


def _split_token_chunks(text: str, model: str) -> list[str]:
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


def _maybe_simulate_failure(fail_rate: float | None) -> JSONResponse | None:
    if fail_rate is None or fail_rate <= 0.0:
        return None
    if fail_rate < 1.0 and random.random() >= fail_rate:
        return None
    status_code = random.choice(
        (status.HTTP_429_TOO_MANY_REQUESTS, status.HTTP_503_SERVICE_UNAVAILABLE)
    )
    error_type = (
        "rate_limit_error"
        if status_code == status.HTTP_429_TOO_MANY_REQUESTS
        else "service_unavailable_error"
    )
    headers = (
        {"Retry-After": "1"}
        if status_code == status.HTTP_429_TOO_MANY_REQUESTS
        else None
    )
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": f"Simulated upstream failure ({status_code})",
                "type": error_type,
                "code": status_code,
            }
        },
        headers=headers,
    )


def _resolve_latency_ms(
    query_latency_ms: float,
    header_latency_ms: float | None,
    body_latency_ms: float | None,
) -> float:
    if header_latency_ms is not None:
        return max(0.0, header_latency_ms)
    if body_latency_ms is not None:
        return max(0.0, body_latency_ms)
    return max(0.0, query_latency_ms)


@router.post("/v1/chat/completions", response_model=None)
async def mock_chat_completions(
    payload: ChatCompletionRequest,
    latency_ms: float = Query(default=0.0, ge=0.0),
    x_mock_latency_ms: float | None = Header(default=None, alias="X-Mock-Latency-Ms", ge=0.0),
    x_mock_fail_rate: float | None = Header(
        default=None, alias="X-Mock-Fail-Rate", ge=0.0, le=1.0
    ),
) -> JSONResponse | StreamingResponse:
    failure_response = _maybe_simulate_failure(x_mock_fail_rate)
    if failure_response is not None:
        return failure_response

    effective_latency_ms = _resolve_latency_ms(
        query_latency_ms=latency_ms,
        header_latency_ms=x_mock_latency_ms,
        body_latency_ms=payload.latency_ms,
    )

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    response_text = _build_response_text(payload)
    message_dicts = [msg.model_dump() for msg in payload.messages]
    prompt_tokens = count_prompt_tokens(message_dicts, payload.model)
    completion_tokens = count_text_tokens(response_text, payload.model)

    if not payload.stream:
        if effective_latency_ms > 0.0:
            await asyncio.sleep(effective_latency_ms / 1000.0)
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": payload.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": response_text,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            },
        )

    chunks = _split_token_chunks(response_text, payload.model)

    async def event_stream() -> AsyncIterator[str]:
        per_chunk_delay_sec = 0.0
        if effective_latency_ms > 0.0:
            initial_delay_sec = (effective_latency_ms / 1000.0) * 0.5
            per_chunk_delay_sec = ((effective_latency_ms / 1000.0) * 0.5) / max(len(chunks), 1)
            await asyncio.sleep(initial_delay_sec)

        role_event = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": payload.model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(role_event, separators=(',', ':'))}\n\n"

        for token_chunk in chunks:
            if per_chunk_delay_sec > 0.0:
                await asyncio.sleep(per_chunk_delay_sec)
            content_event = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": payload.model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": token_chunk},
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(content_event, separators=(',', ':'))}\n\n"

        stop_event = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": payload.model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }
            ],
        }
        yield f"data: {json.dumps(stop_event, separators=(',', ':'))}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        status_code=status.HTTP_200_OK,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
