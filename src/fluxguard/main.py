import logging
import sys
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import httpx
import redis.asyncio as aioredis
import structlog
from fastapi import FastAPI, Request, Response

from fluxguard.circuit_breaker import CircuitBreaker
from fluxguard.config import Settings, get_settings
from fluxguard.metrics import router as metrics_router
from fluxguard.mock_upstream import router as mock_router
from fluxguard.proxy import router as proxy_router
from fluxguard.rate_limiter import RateLimiter
from fluxguard.semantic_cache import SemanticCache


def configure_logging(log_level: str = "INFO") -> None:
    resolved_level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=resolved_level,
        force=True,
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.LOG_LEVEL)
    logger: structlog.stdlib.BoundLogger = structlog.get_logger("fluxguard.main")

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        fastapi_app.state.settings = resolved_settings
        existing_client = getattr(fastapi_app.state, "http_client", None)
        owns_client = not isinstance(existing_client, httpx.AsyncClient)
        if owns_client:
            fastapi_app.state.http_client = httpx.AsyncClient(
                limits=httpx.Limits(
                    max_connections=resolved_settings.HTTP_MAX_CONNECTIONS,
                    max_keepalive_connections=resolved_settings.HTTP_MAX_KEEPALIVE_CONNECTIONS,
                ),
                timeout=httpx.Timeout(resolved_settings.HTTP_TIMEOUT_SECONDS),
            )
        existing_rate_limiter = getattr(fastapi_app.state, "rate_limiter", None)
        owns_rate_limiter = not isinstance(existing_rate_limiter, RateLimiter)
        redis_pool: aioredis.BlockingConnectionPool | None = None
        redis_client: aioredis.Redis | None = None
        if owns_rate_limiter:
            redis_pool = aioredis.BlockingConnectionPool.from_url(
                resolved_settings.REDIS_URL,
                max_connections=resolved_settings.REDIS_MAX_CONNECTIONS,
                timeout=5.0,
                encoding="utf-8",
                decode_responses=False,
                socket_connect_timeout=1.0,
                socket_timeout=2.0,
            )
            redis_client = aioredis.Redis(connection_pool=redis_pool)
            fastapi_app.state.redis_client = redis_client
            fastapi_app.state.rate_limiter = RateLimiter(
                redis_client=redis_client,
                rpm_limit=resolved_settings.DEFAULT_RPM_LIMIT,
                tpm_limit=resolved_settings.DEFAULT_TPM_LIMIT,
                key_prefix=resolved_settings.RATE_LIMIT_KEY_PREFIX,
            )
        existing_cache = getattr(fastapi_app.state, "semantic_cache", None)
        owns_cache = not isinstance(existing_cache, SemanticCache)
        if owns_cache:
            semantic_cache = SemanticCache(
                dsn=resolved_settings.DATABASE_URL,
                similarity_threshold=resolved_settings.SEMANTIC_CACHE_THRESHOLD,
            )
            await semantic_cache.initialize()
            fastapi_app.state.semantic_cache = semantic_cache
        existing_breaker = getattr(fastapi_app.state, "circuit_breaker", None)
        if not isinstance(existing_breaker, CircuitBreaker):
            fastapi_app.state.circuit_breaker = CircuitBreaker(
                failure_threshold=resolved_settings.CIRCUIT_FAILURE_THRESHOLD,
                window_seconds=resolved_settings.CIRCUIT_WINDOW_SECONDS,
                recovery_seconds=resolved_settings.CIRCUIT_RECOVERY_SECONDS,
                fallback_models=resolved_settings.CIRCUIT_FALLBACK_MODELS,
            )
        logger.info(
            "gateway_started",
            upstream_base_url=resolved_settings.UPSTREAM_BASE_URL,
            default_rpm_limit=resolved_settings.DEFAULT_RPM_LIMIT,
            default_tpm_limit=resolved_settings.DEFAULT_TPM_LIMIT,
        )
        try:
            yield
        finally:
            logger.info("gateway_stopping")
            if owns_cache:
                cache_instance = getattr(fastapi_app.state, "semantic_cache", None)
                if isinstance(cache_instance, SemanticCache):
                    await cache_instance.close()
                fastapi_app.state.semantic_cache = None
            if owns_rate_limiter:
                if redis_client is not None:
                    await redis_client.aclose()
                if redis_pool is not None:
                    await redis_pool.disconnect()
                fastapi_app.state.redis_client = None
                fastapi_app.state.rate_limiter = None
            if owns_client:
                client = getattr(fastapi_app.state, "http_client", None)
                if isinstance(client, httpx.AsyncClient):
                    await client.aclose()
                    fastapi_app.state.http_client = None

    fastapi_app = FastAPI(
        title="FluxGuard",
        version="0.1.0",
        lifespan=lifespan,
    )
    fastapi_app.state.settings = resolved_settings

    @fastapi_app.middleware("http")
    async def structured_request_logging(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
        )
        start_time = time.perf_counter()
        try:
            response = await call_next(request)
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            log_fields: dict[str, object] = {
                "status_code": response.status_code,
                "duration_ms": round(duration_ms, 2),
            }
            prompt_tokens = getattr(request.state, "prompt_tokens", None)
            completion_tokens = getattr(request.state, "completion_tokens", None)
            if prompt_tokens is not None:
                log_fields["prompt_tokens"] = prompt_tokens
            if completion_tokens is not None:
                log_fields["completion_tokens"] = completion_tokens
            logger.info("http_request", **log_fields)
            response.headers["X-Request-ID"] = request_id
            return response
        except Exception:
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            logger.exception("http_request_failed", duration_ms=round(duration_ms, 2))
            raise
        finally:
            structlog.contextvars.clear_contextvars()

    fastapi_app.include_router(mock_router)
    fastapi_app.include_router(proxy_router)
    fastapi_app.include_router(metrics_router)

    return fastapi_app


app: FastAPI = create_app()
