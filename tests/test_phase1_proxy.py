import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import tiktoken

from fluxguard.config import Settings
from fluxguard.main import create_app
from fluxguard.proxy import count_prompt_tokens


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        UPSTREAM_BASE_URL="http://testserver/mock",
        REDIS_URL="redis://127.0.0.1:6379/0",
        DATABASE_URL="postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/fluxguard",
        DEFAULT_RPM_LIMIT=60,
        DEFAULT_TPM_LIMIT=100000,
    )


@pytest.fixture
async def gateway_client(test_settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(settings=test_settings)
    upstream_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )
    app.state.http_client = upstream_client
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client,
    ):
        yield client
    await upstream_client.aclose()


async def test_health_endpoint(gateway_client: httpx.AsyncClient) -> None:
    response = await gateway_client.get("/health")
    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "fluxguard"
    assert body["upstream_base_url"] == "http://testserver/mock"
    assert "X-Request-ID" in response.headers


async def test_non_streaming_completion_token_counts_o200k(
    gateway_client: httpx.AsyncClient,
) -> None:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a helpful gateway test assistant."},
        {"role": "user", "content": "Verify FluxGuard phase one token accounting."},
    ]
    payload: dict[str, Any] = {
        "model": "gpt-4o-mini",
        "messages": messages,
        "stream": False,
    }
    response = await gateway_client.post("/v1/chat/completions", json=payload)
    assert response.status_code == 200

    data: dict[str, Any] = response.json()
    assert data["object"] == "chat.completion"
    assert data["model"] == "gpt-4o-mini"
    content: str = data["choices"][0]["message"]["content"]
    assert "FluxGuard mock response" in content

    encoding = tiktoken.get_encoding("o200k_base")
    expected_prompt_tokens = count_prompt_tokens(messages, "gpt-4o-mini")
    expected_completion_tokens = len(encoding.encode(content))

    assert int(response.headers["X-FluxGuard-Prompt-Tokens"]) == expected_prompt_tokens
    assert int(response.headers["X-FluxGuard-Completion-Tokens"]) == expected_completion_tokens
    assert data["usage"]["prompt_tokens"] == expected_prompt_tokens
    assert data["usage"]["completion_tokens"] == expected_completion_tokens
    assert float(response.headers["X-FluxGuard-Latency-Ms"]) >= 0.0


async def test_non_streaming_completion_token_counts_cl100k(
    gateway_client: httpx.AsyncClient,
) -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Count tokens with cl100k_base encoding."},
    ]
    payload: dict[str, Any] = {
        "model": "gpt-4",
        "messages": messages,
        "stream": False,
    }
    response = await gateway_client.post("/v1/chat/completions", json=payload)
    assert response.status_code == 200

    data: dict[str, Any] = response.json()
    content: str = data["choices"][0]["message"]["content"]
    encoding = tiktoken.get_encoding("cl100k_base")
    expected_completion_tokens = len(encoding.encode(content))
    expected_prompt_tokens = count_prompt_tokens(messages, "gpt-4")

    assert int(response.headers["X-FluxGuard-Prompt-Tokens"]) == expected_prompt_tokens
    assert int(response.headers["X-FluxGuard-Completion-Tokens"]) == expected_completion_tokens


async def test_streaming_sse_chunk_assembly(
    gateway_client: httpx.AsyncClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Stream SSE deltas through FluxGuard proxy."},
    ]
    payload: dict[str, Any] = {
        "model": "gpt-4o-mini",
        "messages": messages,
        "stream": True,
    }
    expected_prompt_tokens = count_prompt_tokens(messages, "gpt-4o-mini")

    assembled_parts: list[str] = []
    chunk_events: list[dict[str, Any]] = []
    saw_done = False

    with caplog.at_level("INFO"):
        async with gateway_client.stream(
            "POST",
            "/v1/chat/completions",
            json=payload,
        ) as response:
            assert response.status_code == 200
            assert "text/event-stream" in response.headers["content-type"]
            assert int(response.headers["X-FluxGuard-Prompt-Tokens"]) == expected_prompt_tokens
            assert "X-FluxGuard-Completion-Tokens" in response.headers
            assert float(response.headers["X-FluxGuard-Latency-Ms"]) >= 0.0

            async for line in response.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw_data = line[5:].strip()
                if raw_data == "[DONE]":
                    saw_done = True
                    break
                event = json.loads(raw_data)
                chunk_events.append(event)
                delta = event["choices"][0]["delta"]
                if "content" in delta and isinstance(delta["content"], str):
                    assembled_parts.append(delta["content"])

    assert saw_done is True
    assert len(chunk_events) >= 3
    assert chunk_events[0]["choices"][0]["delta"].get("role") == "assistant"
    assert chunk_events[-1]["choices"][0]["finish_reason"] == "stop"

    assembled_text = "".join(assembled_parts)
    assert "FluxGuard mock response from gpt-4o-mini" in assembled_text
    assert "Stream SSE deltas through FluxGuard proxy." in assembled_text

    encoding = tiktoken.get_encoding("o200k_base")
    expected_completion_tokens = len(encoding.encode(assembled_text))
    assert expected_completion_tokens > 0

    stream_logs: list[dict[str, Any]] = []
    for record in caplog.records:
        try:
            parsed = json.loads(record.getMessage())
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and parsed.get("event") == "chat_completion_stream":
            stream_logs.append(parsed)

    assert len(stream_logs) == 1
    assert stream_logs[0]["prompt_tokens"] == expected_prompt_tokens
    assert stream_logs[0]["completion_tokens"] == expected_completion_tokens


async def test_mock_upstream_failure_simulation_and_latency(
    gateway_client: httpx.AsyncClient,
) -> None:
    payload: dict[str, Any] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Trigger simulated failure."}],
        "stream": False,
    }
    fail_response = await gateway_client.post(
        "/v1/chat/completions",
        json=payload,
        headers={"X-Mock-Fail-Rate": "1.0"},
    )
    assert fail_response.status_code in (429, 503)
    assert "error" in fail_response.json()
    assert int(fail_response.headers["X-FluxGuard-Completion-Tokens"]) == 0
    assert float(fail_response.headers["X-FluxGuard-Latency-Ms"]) >= 0.0

    stream_fail_response = await gateway_client.post(
        "/v1/chat/completions",
        json={**payload, "stream": True},
        headers={"X-Mock-Fail-Rate": "1.0"},
    )
    assert stream_fail_response.status_code in (429, 503)

    delayed_response = await gateway_client.post(
        "/v1/chat/completions",
        json=payload,
        headers={"X-Mock-Latency-Ms": "40"},
    )
    assert delayed_response.status_code == 200
    assert float(delayed_response.headers["X-FluxGuard-Latency-Ms"]) >= 35.0


async def test_lifespan_manages_http_client_pool(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    assert getattr(app.state, "http_client", None) is None
    async with app.router.lifespan_context(app):
        client = getattr(app.state, "http_client", None)
        assert isinstance(client, httpx.AsyncClient)
        assert client.is_closed is False
    assert getattr(app.state, "http_client", None) is None
