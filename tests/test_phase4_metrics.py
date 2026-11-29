import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import redis.asyncio as aioredis

from fluxguard.config import Settings
from fluxguard.main import create_app
from fluxguard.semantic_cache import SemanticCache


async def _cleanup_prefix(redis_url: str, prefix: str) -> None:
    client = aioredis.from_url(redis_url, encoding="utf-8", decode_responses=False)
    try:
        keys = await client.keys(f"{prefix}:*")
        if keys:
            await client.delete(*keys)
    finally:
        await client.aclose()


@pytest.fixture
async def metrics_client() -> AsyncIterator[httpx.AsyncClient]:
    prefix = f"fluxguard:test:{uuid.uuid4().hex}"
    settings = Settings(
        UPSTREAM_BASE_URL="http://testserver/mock",
        REDIS_URL="redis://127.0.0.1:6379/0",
        DATABASE_URL="postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/fluxguard",
        DEFAULT_RPM_LIMIT=60,
        DEFAULT_TPM_LIMIT=100000,
        RATE_LIMIT_KEY_PREFIX=prefix,
    )
    app = create_app(settings=settings)
    cache = SemanticCache(dsn=None, similarity_threshold=settings.SEMANTIC_CACHE_THRESHOLD)
    await cache.initialize()
    app.state.semantic_cache = cache

    upstream_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )
    app.state.http_client = upstream_client

    try:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client,
        ):
            yield client
    finally:
        await upstream_client.aclose()
        await _cleanup_prefix(settings.REDIS_URL, prefix)


async def test_prometheus_metrics_endpoint_tracks_all_families(
    metrics_client: httpx.AsyncClient,
) -> None:
    tenant = f"tenant-metrics-{uuid.uuid4().hex[:6]}"
    payload: dict[str, Any] = {
        "model": "gpt-4o-mini",
        "temperature": 0.1,
        "messages": [
            {
                "role": "user",
                "content": "Notify alice@example.com about FluxGuard Prometheus telemetry.",
            }
        ],
    }

    miss_res = await metrics_client.post(
        "/v1/chat/completions",
        json=payload,
        headers={"X-API-Key": tenant},
    )
    assert miss_res.status_code == 200
    assert miss_res.headers["X-FluxGuard-Cache"] == "MISS"

    hit_res = await metrics_client.post(
        "/v1/chat/completions",
        json=payload,
        headers={"X-API-Key": tenant},
    )
    assert hit_res.status_code == 200
    assert hit_res.headers["X-FluxGuard-Cache"] == "HIT"

    metrics_res = await metrics_client.get("/metrics")
    assert metrics_res.status_code == 200
    body = metrics_res.text

    assert "fluxguard_requests_total{" in body
    assert f'tenant="{tenant}"' in body
    assert 'cache_status="MISS"' in body
    assert 'cache_status="HIT"' in body
    assert "fluxguard_tokens_processed_total{" in body
    assert 'direction="prompt"' in body
    assert 'direction="completion"' in body
    assert 'direction="saved"' in body
    assert 'fluxguard_pii_redactions_total{entity_type="email"}' in body
    assert 'fluxguard_circuit_breaker_state{upstream_route="gpt-4o-mini"}' in body
    assert "fluxguard_upstream_latency_seconds_count" in body
