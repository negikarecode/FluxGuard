import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import redis.asyncio as aioredis
import tiktoken

from fluxguard.config import Settings
from fluxguard.main import create_app
from fluxguard.proxy import count_prompt_tokens
from fluxguard.rate_limiter import RateLimiter
from fluxguard.scrubber import scrub_text, shannon_entropy


@pytest.fixture
def unique_prefix() -> str:
    return f"fluxguard:test:{uuid.uuid4().hex}"


async def _cleanup_prefix(redis_url: str, prefix: str) -> None:
    client = aioredis.from_url(redis_url, encoding="utf-8", decode_responses=False)
    try:
        keys = await client.keys(f"{prefix}:*")
        if keys:
            await client.delete(*keys)
    finally:
        await client.aclose()


def _make_settings(
    unique_prefix: str,
    rpm_limit: int = 60,
    tpm_limit: int = 100000,
    redis_url: str = "redis://127.0.0.1:6379/0",
) -> Settings:
    return Settings(
        UPSTREAM_BASE_URL="http://testserver/mock",
        REDIS_URL=redis_url,
        DATABASE_URL="postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/fluxguard",
        DEFAULT_RPM_LIMIT=rpm_limit,
        DEFAULT_TPM_LIMIT=tpm_limit,
        DEFAULT_COMPLETION_RESERVATION=64,
        RATE_LIMIT_KEY_PREFIX=unique_prefix,
    )


async def _build_client(settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(settings=settings)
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


def test_scrubber_patterns_and_entropy() -> None:
    high_entropy_key = "x9K2mP7vQ4rT8wL1nZ5bC3yH6jF0sD2gA"
    assert shannon_entropy(high_entropy_key) > 4.5

    raw = (
        "aws=AKIAIOSFODNN7EXAMPLE "
        "bearer=Bearer tok_9K4mP8vQ2rT7wL3nZ6bC1yH "
        "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c "
        f"key={high_entropy_key} "
        "email=alice.smith@example.com "
        "phone=+1-555-234-5678 "
        "pan=ABCDE1234F "
        "aadhaar=2345 6789 0123 "
        "safe=regular_identifier_here"
    )
    scrubbed, result = scrub_text(raw)

    assert "AKIAIOSFODNN7EXAMPLE" not in scrubbed
    assert "tok_9K4mP8vQ2rT7wL3nZ6bC1yH" not in scrubbed
    assert "eyJhbGciOiJIUzI1NiJ9" not in scrubbed
    assert high_entropy_key not in scrubbed
    assert "alice.smith@example.com" not in scrubbed
    assert "+1-555-234-5678" not in scrubbed
    assert "ABCDE1234F" not in scrubbed
    assert "2345 6789 0123" not in scrubbed
    assert "regular_identifier_here" in scrubbed

    assert "<REDACTED_AWS_KEY>" in scrubbed
    assert "<REDACTED_BEARER_TOKEN>" in scrubbed
    assert "<REDACTED_JWT>" in scrubbed
    assert "<REDACTED_API_KEY>" in scrubbed
    assert "<REDACTED_EMAIL>" in scrubbed
    assert "<REDACTED_PHONE>" in scrubbed
    assert "<REDACTED_PAN>" in scrubbed
    assert "<REDACTED_AADHAAR>" in scrubbed
    assert result.redacted_count == 8
    assert result.secret_count == 4
    assert result.pii_count == 4


async def test_proxy_masks_pii_and_sets_redacted_count_header(
    unique_prefix: str,
) -> None:
    settings = _make_settings(unique_prefix)
    try:
        async for client in _build_client(settings):
            payload: dict[str, Any] = {
                "model": "gpt-4o-mini",
                "messages": [
                    {
                        "role": "user",
                        "content": "Contact alice@example.com or +1-555-234-5678 PAN ABCDE1234F",
                    }
                ],
                "stream": False,
            }
            response = await client.post(
                "/v1/chat/completions",
                json=payload,
                headers={"X-API-Key": "tenant-mask"},
            )
            assert response.status_code == 200
            assert int(response.headers["X-FluxGuard-Redacted-Count"]) == 3
            assistant_text: str = response.json()["choices"][0]["message"]["content"]
            assert "alice@example.com" not in assistant_text
            assert "555-234-5678" not in assistant_text
            assert "ABCDE1234F" not in assistant_text
            assert "<REDACTED_EMAIL>" in assistant_text
    finally:
        await _cleanup_prefix(settings.REDIS_URL, unique_prefix)


async def test_strict_policy_rejects_secret_with_422(
    unique_prefix: str,
) -> None:
    settings = _make_settings(unique_prefix, rpm_limit=5, tpm_limit=1000)
    try:
        async for client in _build_client(settings):
            blocked = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [
                        {
                            "role": "user",
                            "content": "My AWS key is AKIAIOSFODNN7EXAMPLE please store it.",
                        }
                    ],
                },
                headers={
                    "X-API-Key": "tenant-strict",
                    "X-FluxGuard-Policy": "strict",
                },
            )
            assert blocked.status_code == 422
            assert blocked.json()["error"]["type"] == "policy_violation"
            assert int(blocked.headers["X-FluxGuard-Redacted-Count"]) == 1

            allowed = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Hello clean gateway."}],
                },
                headers={
                    "X-API-Key": "tenant-strict",
                    "X-FluxGuard-Policy": "strict",
                },
            )
            assert allowed.status_code == 200
            assert int(allowed.headers["X-FluxGuard-Redacted-Count"]) == 0
    finally:
        await _cleanup_prefix(settings.REDIS_URL, unique_prefix)


async def test_exact_lua_reservation_and_refund_reconciliation(
    unique_prefix: str,
) -> None:
    redis_url = "redis://127.0.0.1:6379/0"
    redis_client = aioredis.from_url(redis_url, encoding="utf-8", decode_responses=False)
    limiter = RateLimiter(
        redis_client=redis_client,
        rpm_limit=10,
        tpm_limit=1000,
        key_prefix=unique_prefix,
    )
    fixed_now = 1_700_000_000_000
    try:
        res1 = await limiter.reserve(api_key="tenant-exact", tokens=350, now_ms=fixed_now)
        assert res1.allowed is True
        assert res1.used_fallback is False
        assert res1.remaining_requests == 9
        assert res1.remaining_tokens == 650

        rec1 = await limiter.reconcile(
            api_key="tenant-exact",
            reserved_completion_tokens=300,
            actual_completion_tokens=40,
            now_ms=fixed_now,
        )
        assert rec1.allowed is True
        assert rec1.remaining_tokens == 910
    finally:
        await _cleanup_prefix(redis_url, unique_prefix)
        await redis_client.aclose()


async def test_streaming_proxy_reservation_and_post_stream_refund(
    unique_prefix: str,
) -> None:
    settings = _make_settings(unique_prefix, rpm_limit=10, tpm_limit=500)
    redis_client = aioredis.from_url(settings.REDIS_URL, encoding="utf-8", decode_responses=False)
    try:
        async for client in _build_client(settings):
            messages: list[dict[str, Any]] = [
                {"role": "user", "content": "Verify pre-stream reserve and post-stream refund."}
            ]
            prompt_tokens = count_prompt_tokens(messages, "gpt-4o-mini")
            max_tokens = 300

            assembled_parts: list[str] = []
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "stream": True,
                },
                headers={"X-API-Key": "tenant-stream"},
            ) as response:
                assert response.status_code == 200
                expected_reserved_remaining = 500 - (prompt_tokens + max_tokens)
                assert (
                    int(response.headers["X-RateLimit-Remaining-Tokens"])
                    == expected_reserved_remaining
                )

                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    event = json.loads(raw)
                    delta = event["choices"][0]["delta"]
                    if isinstance(delta.get("content"), str):
                        assembled_parts.append(delta["content"])

            actual_completion_tokens = len(
                tiktoken.get_encoding("o200k_base").encode("".join(assembled_parts))
            )
            bucket_key = f"{unique_prefix}:tenant-stream"
            raw_tpm = await redis_client.hget(bucket_key, "tpm_tokens")
            assert raw_tpm is not None
            post_stream_tpm = float(
                raw_tpm.decode("utf-8") if isinstance(raw_tpm, bytes) else raw_tpm
            )
            expected_post_stream = 500 - (prompt_tokens + actual_completion_tokens)
            assert expected_post_stream <= post_stream_tpm <= expected_post_stream + 5.0
    finally:
        await _cleanup_prefix(settings.REDIS_URL, unique_prefix)
        await redis_client.aclose()


async def test_rate_limit_429_headers_when_exhausted(unique_prefix: str) -> None:
    settings = _make_settings(unique_prefix, rpm_limit=2, tpm_limit=10000)
    try:
        async for client in _build_client(settings):
            payload: dict[str, Any] = {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "Short test."}],
                "max_tokens": 20,
            }
            r1 = await client.post(
                "/v1/chat/completions",
                json=payload,
                headers={"X-API-Key": "tenant-rpm"},
            )
            r2 = await client.post(
                "/v1/chat/completions",
                json=payload,
                headers={"X-API-Key": "tenant-rpm"},
            )
            r3 = await client.post(
                "/v1/chat/completions",
                json=payload,
                headers={"X-API-Key": "tenant-rpm"},
            )
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert r3.status_code == 429
            assert int(r3.headers["Retry-After"]) >= 1
            assert "X-RateLimit-Remaining-Tokens" in r3.headers
    finally:
        await _cleanup_prefix(settings.REDIS_URL, unique_prefix)


async def test_concurrent_burst_zero_race_condition_leaks(
    unique_prefix: str,
) -> None:
    redis_url = "redis://127.0.0.1:6379/0"
    redis_client = aioredis.from_url(redis_url, encoding="utf-8", decode_responses=False)
    limiter = RateLimiter(
        redis_client=redis_client,
        rpm_limit=5,
        tpm_limit=500,
        key_prefix=unique_prefix,
    )
    fixed_now = 1_700_000_000_000
    try:
        direct_decisions = await asyncio.gather(
            *[
                limiter.reserve(api_key="burst-direct", tokens=100, now_ms=fixed_now)
                for _ in range(20)
            ]
        )
        allowed_direct = [d for d in direct_decisions if d.allowed]
        denied_direct = [d for d in direct_decisions if not d.allowed]
        assert len(allowed_direct) == 5
        assert len(denied_direct) == 15
    finally:
        await _cleanup_prefix(redis_url, unique_prefix)
        await redis_client.aclose()

    settings = _make_settings(unique_prefix, rpm_limit=5, tpm_limit=100000)
    try:
        async for client in _build_client(settings):
            payload: dict[str, Any] = {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "Burst test request."}],
                "max_tokens": 30,
            }
            responses = await asyncio.gather(
                *[
                    client.post(
                        "/v1/chat/completions",
                        json=payload,
                        headers={"X-API-Key": "burst-http"},
                    )
                    for _ in range(20)
                ]
            )
            ok_count = sum(1 for r in responses if r.status_code == 200)
            throttled_count = sum(1 for r in responses if r.status_code == 429)
            assert ok_count == 5
            assert throttled_count == 15
    finally:
        await _cleanup_prefix(settings.REDIS_URL, unique_prefix)


async def test_redis_unreachable_falls_back_to_in_memory(
    unique_prefix: str,
) -> None:
    settings = _make_settings(
        unique_prefix,
        rpm_limit=2,
        tpm_limit=10000,
        redis_url="redis://127.0.0.1:1/0",
    )
    async for client in _build_client(settings):
        payload: dict[str, Any] = {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Fallback resilience check."}],
            "max_tokens": 30,
        }
        r1 = await client.post(
            "/v1/chat/completions",
            json=payload,
            headers={"X-API-Key": "tenant-fallback"},
        )
        r2 = await client.post(
            "/v1/chat/completions",
            json=payload,
            headers={"X-API-Key": "tenant-fallback"},
        )
        r3 = await client.post(
            "/v1/chat/completions",
            json=payload,
            headers={"X-API-Key": "tenant-fallback"},
        )
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r3.status_code == 429
        assert int(r3.headers["Retry-After"]) >= 1
