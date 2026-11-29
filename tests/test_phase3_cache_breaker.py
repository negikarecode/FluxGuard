import json
import uuid
from collections.abc import AsyncIterator
from types import TracebackType
from typing import Any

import httpx
import redis.asyncio as aioredis
from pgvector import Vector

from fluxguard.circuit_breaker import CircuitBreaker, CircuitState
from fluxguard.config import Settings
from fluxguard.main import create_app
from fluxguard.semantic_cache import (
    LocalFeatureHashEmbedder,
    SemanticCache,
    cosine_similarity,
)


class _FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now: float = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeAsyncpgConnection:
    def __init__(self) -> None:
        self.executed_sql: list[str] = []
        self.stored_rows: list[tuple[Any, ...]] = []

    async def execute(self, query: str, *args: Any) -> str:
        self.executed_sql.append(query)
        if query.lstrip().upper().startswith("INSERT INTO SEMANTIC_CACHE"):
            self.stored_rows.append(args)
        return "OK"

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        self.executed_sql.append(query)
        query_vec: Vector = args[0]
        tenant_id: str = args[1]
        model_name: str = args[2]
        threshold: float = args[3]
        query_list = query_vec.to_list()
        for row in self.stored_rows:
            r_tenant, r_model, r_hash, r_vec, r_payload, r_saved = row
            if r_tenant != tenant_id or r_model != model_name:
                continue
            sim = cosine_similarity(query_list, r_vec.to_list())
            if sim >= threshold:
                return {
                    "tenant_id": r_tenant,
                    "model_name": r_model,
                    "prompt_hash": r_hash,
                    "response_payload": r_payload,
                    "token_count_saved": r_saved,
                    "similarity": sim,
                }
        return None


class _FakeAcquireCtx:
    def __init__(self, conn: _FakeAsyncpgConnection) -> None:
        self._conn = conn

    async def __aenter__(self) -> _FakeAsyncpgConnection:
        return self._conn

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None


class _FakeAsyncpgPool:
    def __init__(self) -> None:
        self.conn = _FakeAsyncpgConnection()
        self.closed = False

    def acquire(self) -> _FakeAcquireCtx:
        return _FakeAcquireCtx(self.conn)

    async def close(self) -> None:
        self.closed = True


class _StaticEmbedder:
    async def embed(self, text: str) -> list[float]:
        vec = [0.0] * 256
        vec[0] = 1.0
        return vec


async def _cleanup_prefix(redis_url: str, prefix: str) -> None:
    client = aioredis.from_url(redis_url, encoding="utf-8", decode_responses=False)
    try:
        keys = await client.keys(f"{prefix}:*")
        if keys:
            await client.delete(*keys)
    finally:
        await client.aclose()


def _make_settings(prefix: str, fallback_models: dict[str, str] | None = None) -> Settings:
    return Settings(
        UPSTREAM_BASE_URL="http://testserver/mock",
        REDIS_URL="redis://127.0.0.1:6379/0",
        DATABASE_URL="postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/fluxguard",
        DEFAULT_RPM_LIMIT=100,
        DEFAULT_TPM_LIMIT=10000,
        DEFAULT_COMPLETION_RESERVATION=100,
        RATE_LIMIT_KEY_PREFIX=prefix,
        CIRCUIT_FAILURE_THRESHOLD=5,
        CIRCUIT_WINDOW_SECONDS=30.0,
        CIRCUIT_RECOVERY_SECONDS=15.0,
        CIRCUIT_FALLBACK_MODELS=fallback_models or {},
    )


async def _build_client(
    settings: Settings,
    circuit_breaker: CircuitBreaker | None = None,
    transport_handler: Any | None = None,
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(settings=settings)
    cache = SemanticCache(dsn=None, similarity_threshold=settings.SEMANTIC_CACHE_THRESHOLD)
    await cache.initialize()
    app.state.semantic_cache = cache

    if circuit_breaker is not None:
        app.state.circuit_breaker = circuit_breaker

    upstream_client = httpx.AsyncClient(
        transport=(
            httpx.MockTransport(transport_handler)
            if transport_handler is not None
            else httpx.ASGITransport(app=app)
        ),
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


async def test_semantic_cache_pgvector_schema_and_queries() -> None:
    fake_pool = _FakeAsyncpgPool()
    cache = SemanticCache(pool=fake_pool, similarity_threshold=0.94)
    await cache.initialize()

    joined_sql = "\n".join(fake_pool.conn.executed_sql)
    assert "CREATE EXTENSION IF NOT EXISTS vector" in joined_sql
    assert "CREATE TABLE IF NOT EXISTS semantic_cache" in joined_sql
    assert "embedding vector(256)" in joined_sql
    assert "USING hnsw (embedding vector_cosine_ops)" in joined_sql

    payload = {"id": "chatcmpl-1", "choices": [{"message": {"role": "assistant", "content": "Paris"}}]}
    await cache.store(
        tenant_id="tenant-a",
        model_name="gpt-4o-mini",
        prompt_text="user:What is the capital of France and why is it famous?",
        response_payload=payload,
        token_count_saved=42,
    )

    hit = await cache.lookup(
        tenant_id="tenant-a",
        model_name="gpt-4o-mini",
        prompt_text="user:What is the capital of France and why is it so famous?",
    )
    assert hit is not None
    assert hit.similarity >= 0.94
    assert hit.response_payload["choices"][0]["message"]["content"] == "Paris"
    assert hit.token_count_saved == 42

    isolated = await cache.lookup(
        tenant_id="tenant-b",
        model_name="gpt-4o-mini",
        prompt_text="user:What is the capital of France and why is it so famous?",
    )
    assert isolated is None


async def test_local_embedder_and_pluggable_provider() -> None:
    embedder = LocalFeatureHashEmbedder()
    v1 = await embedder.embed("What is the capital of France and why is it famous?")
    v2 = await embedder.embed("What is the capital of France and why is it so famous?")
    v3 = await embedder.embed("Explain Kubernetes horizontal pod autoscaling architecture.")

    assert len(v1) == 256
    assert abs(sum(x * x for x in v1) - 1.0) < 1e-6
    assert cosine_similarity(v1, v2) >= 0.94
    assert cosine_similarity(v1, v3) < 0.94

    custom_cache = SemanticCache(embedder=_StaticEmbedder(), similarity_threshold=0.94)
    await custom_cache.initialize()
    await custom_cache.store("t1", "gpt-4o-mini", "any", {"ok": True}, 10)
    custom_hit = await custom_cache.lookup("t1", "gpt-4o-mini", "different")
    assert custom_hit is not None
    assert custom_hit.response_payload == {"ok": True}


async def test_semantic_cache_hit_near_identical_and_rate_limit_refund() -> None:
    prefix = f"fluxguard:test:{uuid.uuid4().hex}"
    settings = _make_settings(prefix)
    upstream_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            status_code=200,
            json={
                "id": f"chatcmpl-{upstream_calls}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Paris is the capital of France and is famous for art and history.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 13, "total_tokens": 33},
            },
        )

    try:
        async for client in _build_client(settings, transport_handler=handler):
            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "temperature": 0.1,
                    "max_tokens": 100,
                    "messages": [
                        {
                            "role": "user",
                            "content": "What is the capital of France and why is it famous?",
                        }
                    ],
                },
                headers={"X-API-Key": "tenant-cache-1"},
            )
            assert r1.status_code == 200
            assert r1.headers["X-FluxGuard-Cache"] == "MISS"
            assert upstream_calls == 1
            remaining_after_miss = int(r1.headers["X-RateLimit-Remaining-Tokens"])

            r2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "temperature": 0.1,
                    "max_tokens": 100,
                    "messages": [
                        {
                            "role": "user",
                            "content": "What is the capital of France and why is it so famous?",
                        }
                    ],
                },
                headers={"X-API-Key": "tenant-cache-1"},
            )
            assert r2.status_code == 200
            assert r2.headers["X-FluxGuard-Cache"] == "HIT"
            assert upstream_calls == 1
            assert (
                r2.json()["choices"][0]["message"]["content"]
                == "Paris is the capital of France and is famous for art and history."
            )
            remaining_after_hit = int(r2.headers["X-RateLimit-Remaining-Tokens"])
            assert remaining_after_hit >= remaining_after_miss

            streamed_parts: list[str] = []
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "temperature": 0.0,
                    "stream": True,
                    "messages": [
                        {
                            "role": "user",
                            "content": "What is the capital of France and why is it so famous?",
                        }
                    ],
                },
                headers={"X-API-Key": "tenant-cache-1"},
            ) as stream_res:
                assert stream_res.status_code == 200
                assert stream_res.headers["X-FluxGuard-Cache"] == "HIT"
                async for line in stream_res.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    delta = chunk["choices"][0]["delta"]
                    if isinstance(delta.get("content"), str):
                        streamed_parts.append(delta["content"])
            assert upstream_calls == 1
            assert (
                "".join(streamed_parts)
                == "Paris is the capital of France and is famous for art and history."
            )
    finally:
        await _cleanup_prefix(settings.REDIS_URL, prefix)


async def test_semantic_cache_tenant_isolation_and_bypass() -> None:
    prefix = f"fluxguard:test:{uuid.uuid4().hex}"
    settings = _make_settings(prefix)
    try:
        async for client in _build_client(settings):
            prompt = "Explain asynchronous distributed rate limiting with Redis Lua scripts."
            res_a = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "temperature": 0.1,
                    "messages": [{"role": "user", "content": prompt}],
                },
                headers={"X-API-Key": "tenant-alpha"},
            )
            assert res_a.status_code == 200
            assert res_a.headers["X-FluxGuard-Cache"] == "MISS"

            res_b = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "temperature": 0.1,
                    "messages": [{"role": "user", "content": prompt}],
                },
                headers={"X-API-Key": "tenant-beta"},
            )
            assert res_b.status_code == 200
            assert res_b.headers["X-FluxGuard-Cache"] == "MISS"

            res_a_other_model = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4",
                    "temperature": 0.1,
                    "messages": [{"role": "user", "content": prompt}],
                },
                headers={"X-API-Key": "tenant-alpha"},
            )
            assert res_a_other_model.status_code == 200
            assert res_a_other_model.headers["X-FluxGuard-Cache"] == "MISS"

            res_bypass = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "temperature": 0.1,
                    "messages": [{"role": "user", "content": prompt}],
                },
                headers={
                    "X-API-Key": "tenant-alpha",
                    "X-FluxGuard-Cache-Bypass": "true",
                },
            )
            assert res_bypass.status_code == 200
            assert res_bypass.headers["X-FluxGuard-Cache"] == "BYPASS"

            res_high_temp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "temperature": 0.8,
                    "messages": [{"role": "user", "content": prompt}],
                },
                headers={"X-API-Key": "tenant-alpha"},
            )
            assert res_high_temp.status_code == 200
            assert res_high_temp.headers["X-FluxGuard-Cache"] == "BYPASS"
    finally:
        await _cleanup_prefix(settings.REDIS_URL, prefix)


async def test_circuit_breaker_trips_open_and_recovers_in_half_open() -> None:
    prefix = f"fluxguard:test:{uuid.uuid4().hex}"
    settings = _make_settings(prefix)
    clock = _FakeClock(1000.0)
    breaker = CircuitBreaker(
        failure_threshold=5,
        window_seconds=30.0,
        recovery_seconds=15.0,
        clock=clock,
    )

    upstream_status = 503
    upstream_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        if upstream_status >= 500:
            return httpx.Response(
                status_code=upstream_status,
                json={"error": {"message": "Service unavailable", "code": 503}},
            )
        return httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-recovered",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Recovered upstream."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        )

    payload: dict[str, Any] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Circuit breaker health probe."}],
    }

    try:
        async for client in _build_client(
            settings,
            circuit_breaker=breaker,
            transport_handler=handler,
        ):
            for _ in range(5):
                res = await client.post(
                    "/v1/chat/completions",
                    json=payload,
                    headers={"X-API-Key": "tenant-cb"},
                )
                assert res.status_code == 503
                assert res.headers["X-FluxGuard-Circuit-State"] == "CLOSED"

            assert await breaker.get_state("gpt-4o-mini") == CircuitState.CLOSED
            assert upstream_calls == 5

            trip_res = await client.post(
                "/v1/chat/completions",
                json=payload,
                headers={"X-API-Key": "tenant-cb"},
            )
            assert trip_res.status_code == 503
            assert trip_res.headers["X-FluxGuard-Circuit-State"] == "OPEN"
            assert await breaker.get_state("gpt-4o-mini") == CircuitState.OPEN
            assert upstream_calls == 6

            fast_fail = await client.post(
                "/v1/chat/completions",
                json=payload,
                headers={"X-API-Key": "tenant-cb"},
            )
            assert fast_fail.status_code == 503
            assert fast_fail.headers["X-FluxGuard-Circuit-State"] == "OPEN"
            assert upstream_calls == 6

            clock.advance(15.0)
            assert await breaker.get_state("gpt-4o-mini") == CircuitState.HALF_OPEN

            failed_probe = await client.post(
                "/v1/chat/completions",
                json=payload,
                headers={"X-API-Key": "tenant-cb"},
            )
            assert failed_probe.status_code == 503
            assert failed_probe.headers["X-FluxGuard-Circuit-State"] == "OPEN"
            assert upstream_calls == 7
            assert await breaker.get_state("gpt-4o-mini") == CircuitState.OPEN

            clock.advance(15.0)
            upstream_status = 200
            recovered = await client.post(
                "/v1/chat/completions",
                json=payload,
                headers={"X-API-Key": "tenant-cb"},
            )
            assert recovered.status_code == 200
            assert recovered.headers["X-FluxGuard-Circuit-State"] == "CLOSED"
            assert await breaker.get_state("gpt-4o-mini") == CircuitState.CLOSED
            assert upstream_calls == 8
    finally:
        await _cleanup_prefix(settings.REDIS_URL, prefix)


async def test_circuit_breaker_reroutes_to_fallback_model_when_open() -> None:
    prefix = f"fluxguard:test:{uuid.uuid4().hex}"
    settings = _make_settings(prefix, fallback_models={"gpt-4o": "gpt-4o-mini"})
    clock = _FakeClock(500.0)
    breaker = CircuitBreaker(
        failure_threshold=5,
        window_seconds=30.0,
        recovery_seconds=15.0,
        fallback_models={"gpt-4o": "gpt-4o-mini"},
        clock=clock,
    )

    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requested_model = str(body["model"])
        seen_models.append(requested_model)
        if requested_model == "gpt-4o":
            return httpx.Response(status_code=503, json={"error": {"message": "503"}})
        return httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-fallback",
                "object": "chat.completion",
                "created": 1700000000,
                "model": requested_model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Handled by fallback."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
            },
        )

    try:
        async for client in _build_client(
            settings,
            circuit_breaker=breaker,
            transport_handler=handler,
        ):
            for _ in range(6):
                res = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gpt-4o",
                        "messages": [{"role": "user", "content": "Primary model test."}],
                    },
                    headers={"X-API-Key": "tenant-fb"},
                )
                assert res.status_code == 503

            assert await breaker.get_state("gpt-4o") == CircuitState.OPEN

            rerouted = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "Primary model test."}],
                },
                headers={"X-API-Key": "tenant-fb"},
            )
            assert rerouted.status_code == 200
            assert rerouted.headers["X-FluxGuard-Circuit-State"] == "OPEN"
            assert rerouted.headers["X-FluxGuard-Fallback-Model"] == "gpt-4o-mini"
            assert rerouted.json()["model"] == "gpt-4o-mini"
            assert seen_models[-1] == "gpt-4o-mini"
    finally:
        await _cleanup_prefix(settings.REDIS_URL, prefix)
