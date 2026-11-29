import asyncio
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import structlog
from redis.asyncio import Redis
from redis.exceptions import NoScriptError, RedisError

logger: structlog.stdlib.BoundLogger = structlog.get_logger("fluxguard.rate_limiter")

DEFAULT_LUA_SCRIPT_PATH: Path = Path(__file__).resolve().parent / "lua" / "token_bucket.lua"


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    allowed: bool
    remaining_requests: int
    remaining_tokens: int
    retry_after: int
    used_fallback: bool = False


@dataclass(slots=True)
class _InMemoryBucket:
    rpm_tokens: float
    tpm_tokens: float
    last_refill_ms: int


class RateLimiter:
    def __init__(
        self,
        redis_client: Redis | None,
        rpm_limit: int,
        tpm_limit: int,
        key_prefix: str = "fluxguard:ratelimit",
        lua_script_path: Path = DEFAULT_LUA_SCRIPT_PATH,
    ) -> None:
        self._redis: Redis | None = redis_client
        self._rpm_limit: int = max(1, rpm_limit)
        self._tpm_limit: int = max(1, tpm_limit)
        self._key_prefix: str = key_prefix.rstrip(":")
        self._lua_script: str = lua_script_path.read_text(encoding="utf-8")
        self._script_sha: str | None = None
        self._sha_lock: asyncio.Lock = asyncio.Lock()
        self._memory_buckets: dict[str, _InMemoryBucket] = {}
        self._memory_lock: asyncio.Lock = asyncio.Lock()

    def bucket_key(self, api_key: str) -> str:
        normalized = api_key.strip() or "anonymous"
        return f"{self._key_prefix}:{normalized}"

    async def _ensure_script_sha(self, force_reload: bool = False) -> str:
        if self._redis is None:
            raise RedisError("Redis client is not configured")
        if not force_reload and self._script_sha is not None:
            return self._script_sha
        async with self._sha_lock:
            if not force_reload and self._script_sha is not None:
                return self._script_sha
            sha = await self._redis.script_load(self._lua_script)
            self._script_sha = sha.decode("utf-8") if isinstance(sha, bytes) else str(sha)
            return self._script_sha

    async def _eval_redis(
        self,
        key: str,
        mode: str,
        now_ms: int,
        delta: int,
    ) -> RateLimitDecision:
        if self._redis is None:
            raise RedisError("Redis client is not configured")

        args: tuple[str, str, str, str, str] = (
            mode,
            str(now_ms),
            str(self._rpm_limit),
            str(self._tpm_limit),
            str(delta),
        )
        sha = await self._ensure_script_sha(force_reload=False)
        try:
            raw_result: Any = await self._redis.evalsha(sha, 1, key, *args)
        except NoScriptError:
            sha = await self._ensure_script_sha(force_reload=True)
            raw_result = await self._redis.evalsha(sha, 1, key, *args)

        return RateLimitDecision(
            allowed=bool(int(raw_result[0])),
            remaining_requests=int(raw_result[1]),
            remaining_tokens=int(raw_result[2]),
            retry_after=int(raw_result[3]),
            used_fallback=False,
        )

    async def _eval_memory(
        self,
        key: str,
        mode: str,
        now_ms: int,
        delta: int,
    ) -> RateLimitDecision:
        rpm_rate = self._rpm_limit / 60000.0
        tpm_rate = self._tpm_limit / 60000.0

        async with self._memory_lock:
            bucket = self._memory_buckets.get(key)
            if bucket is None:
                bucket = _InMemoryBucket(
                    rpm_tokens=float(self._rpm_limit),
                    tpm_tokens=float(self._tpm_limit),
                    last_refill_ms=now_ms,
                )
                self._memory_buckets[key] = bucket
            else:
                elapsed_ms = max(0, now_ms - bucket.last_refill_ms)
                bucket.rpm_tokens = min(
                    float(self._rpm_limit),
                    bucket.rpm_tokens + elapsed_ms * rpm_rate,
                )
                bucket.tpm_tokens = min(
                    float(self._tpm_limit),
                    bucket.tpm_tokens + elapsed_ms * tpm_rate,
                )
                bucket.last_refill_ms = max(bucket.last_refill_ms, now_ms)

            if mode == "refund":
                bucket.tpm_tokens = max(
                    0.0,
                    min(float(self._tpm_limit), bucket.tpm_tokens + float(delta)),
                )
                return RateLimitDecision(
                    allowed=True,
                    remaining_requests=math.floor(bucket.rpm_tokens),
                    remaining_tokens=math.floor(bucket.tpm_tokens),
                    retry_after=0,
                    used_fallback=True,
                )

            req_cost = 1.0
            tok_cost = float(max(0, delta))
            if bucket.rpm_tokens >= req_cost and bucket.tpm_tokens >= tok_cost:
                bucket.rpm_tokens -= req_cost
                bucket.tpm_tokens -= tok_cost
                return RateLimitDecision(
                    allowed=True,
                    remaining_requests=math.floor(bucket.rpm_tokens),
                    remaining_tokens=math.floor(bucket.tpm_tokens),
                    retry_after=0,
                    used_fallback=True,
                )

            rpm_wait_ms = (
                (req_cost - bucket.rpm_tokens) / rpm_rate
                if bucket.rpm_tokens < req_cost and rpm_rate > 0.0
                else 0.0
            )
            tpm_wait_ms = (
                (tok_cost - bucket.tpm_tokens) / tpm_rate
                if bucket.tpm_tokens < tok_cost and tpm_rate > 0.0
                else 0.0
            )
            wait_ms = max(rpm_wait_ms, tpm_wait_ms)
            retry_after = max(1, math.ceil(wait_ms / 1000.0))
            return RateLimitDecision(
                allowed=False,
                remaining_requests=math.floor(bucket.rpm_tokens),
                remaining_tokens=math.floor(bucket.tpm_tokens),
                retry_after=retry_after,
                used_fallback=True,
            )

    async def _execute(
        self,
        api_key: str,
        mode: str,
        delta: int,
        now_ms: int | None = None,
    ) -> RateLimitDecision:
        timestamp_ms = int(time.time() * 1000) if now_ms is None else now_ms
        key = self.bucket_key(api_key)
        if self._redis is not None:
            try:
                return await self._eval_redis(
                    key=key,
                    mode=mode,
                    now_ms=timestamp_ms,
                    delta=delta,
                )
            except (RedisError, OSError, TimeoutError) as exc:
                logger.warning(
                    "rate_limiter_redis_fallback",
                    key=key,
                    mode=mode,
                    error=str(exc),
                )
        return await self._eval_memory(
            key=key,
            mode=mode,
            now_ms=timestamp_ms,
            delta=delta,
        )

    async def reserve(
        self,
        api_key: str,
        tokens: int,
        now_ms: int | None = None,
    ) -> RateLimitDecision:
        return await self._execute(
            api_key=api_key,
            mode="reserve",
            delta=max(0, tokens),
            now_ms=now_ms,
        )

    async def reconcile(
        self,
        api_key: str,
        reserved_completion_tokens: int,
        actual_completion_tokens: int,
        now_ms: int | None = None,
    ) -> RateLimitDecision:
        refund_delta = reserved_completion_tokens - actual_completion_tokens
        return await self._execute(
            api_key=api_key,
            mode="refund",
            delta=refund_delta,
            now_ms=now_ms,
        )
