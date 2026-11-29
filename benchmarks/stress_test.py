import argparse
import asyncio
import json
import logging
import math
import re
import socket
import time
import uuid
from dataclasses import dataclass
from typing import Any

import httpx
import redis.asyncio as aioredis
import uvicorn

from fluxguard.config import Settings
from fluxguard.main import create_app


@dataclass(frozen=True, slots=True)
class RequestResult:
    group: str
    stream: bool
    status_code: int
    latency_ms: float
    cache_status: str
    redacted_count: int
    prompt_tokens: int
    completion_tokens: int
    remaining_tokens: int | None
    exception_error: str | None = None


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def _format_percentiles(values: list[float]) -> str:
    if not values:
        return "n/a"
    ordered = sorted(values)
    p50 = _percentile(ordered, 50.0)
    p95 = _percentile(ordered, 95.0)
    p99 = _percentile(ordered, 99.0)
    return f"{p50:.2f} ms / {p95:.2f} ms / {p99:.2f} ms"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _parse_saved_tokens_from_metrics(metrics_text: str) -> int:
    total = 0.0
    pattern = re.compile(
        r'^fluxguard_tokens_processed_total\{[^}]*direction="saved"[^}]*\}\s+([0-9eE.+_-]+)$',
        re.MULTILINE,
    )
    for match in pattern.finditer(metrics_text):
        total += float(match.group(1))
    return int(total)


async def _send_chat_request(
    client: httpx.AsyncClient,
    group: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    delay_seconds: float = 0.0,
    semaphore: asyncio.Semaphore | None = None,
) -> RequestResult:
    if delay_seconds > 0.0:
        await asyncio.sleep(delay_seconds)

    if semaphore is None:
        return await _execute_request(client, group, payload, headers)
    async with semaphore:
        return await _execute_request(client, group, payload, headers)


async def _execute_request(
    client: httpx.AsyncClient,
    group: str,
    payload: dict[str, Any],
    headers: dict[str, str],
) -> RequestResult:
    stream = bool(payload.get("stream", False))
    start_time = time.perf_counter()
    try:
        if not stream:
            response = await client.post("/v1/chat/completions", json=payload, headers=headers)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            raw_remaining = response.headers.get("X-RateLimit-Remaining-Tokens")
            return RequestResult(
                group=group,
                stream=False,
                status_code=response.status_code,
                latency_ms=elapsed_ms,
                cache_status=response.headers.get("X-FluxGuard-Cache", "NONE"),
                redacted_count=int(response.headers.get("X-FluxGuard-Redacted-Count", "0")),
                prompt_tokens=int(response.headers.get("X-FluxGuard-Prompt-Tokens", "0")),
                completion_tokens=int(response.headers.get("X-FluxGuard-Completion-Tokens", "0")),
                remaining_tokens=int(raw_remaining) if raw_remaining is not None else None,
            )

        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json=payload,
            headers=headers,
        ) as response:
            status_code = response.status_code
            cache_status = response.headers.get("X-FluxGuard-Cache", "NONE")
            redacted_count = int(response.headers.get("X-FluxGuard-Redacted-Count", "0"))
            prompt_tokens = int(response.headers.get("X-FluxGuard-Prompt-Tokens", "0"))
            raw_remaining = response.headers.get("X-RateLimit-Remaining-Tokens")
            completion_tokens = 0
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw_data = line[5:].strip()
                if raw_data == "[DONE]":
                    break
                try:
                    event = json.loads(raw_data)
                except json.JSONDecodeError:
                    continue
                choices = event.get("choices") if isinstance(event, dict) else None
                if isinstance(choices, list) and choices:
                    delta = choices[0].get("delta", {})
                    if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                        completion_tokens += 1
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return RequestResult(
                group=group,
                stream=True,
                status_code=status_code,
                latency_ms=elapsed_ms,
                cache_status=cache_status,
                redacted_count=redacted_count,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                remaining_tokens=int(raw_remaining) if raw_remaining is not None else None,
            )
    except (httpx.HTTPError, ValueError, RuntimeError) as exc:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return RequestResult(
            group=group,
            stream=stream,
            status_code=0,
            latency_ms=elapsed_ms,
            cache_status="ERROR",
            redacted_count=0,
            prompt_tokens=0,
            completion_tokens=0,
            remaining_tokens=None,
            exception_error=str(exc),
        )


def _build_workload(run_id: str) -> list[tuple[str, dict[str, Any], dict[str, str], float]]:
    tasks: list[tuple[str, dict[str, Any], dict[str, str], float]] = []

    cache_prompts = [
        "Explain semantic vector caching with pgvector HNSW cosine distance.",
        "Describe Redis Lua atomic token bucket rate limiting for API gateways.",
        "Summarize circuit breaker state transitions from closed to open to half open.",
    ]
    for idx in range(150):
        tenant_idx = idx % 3
        wave = idx // 3
        prompt = cache_prompts[tenant_idx]
        if wave > 0 and wave % 2 == 0:
            prompt = f"{prompt} Please explain clearly."
        stream = idx % 2 == 1
        delay = 0.0 if wave == 0 else 0.08 + (wave * 0.004)
        payload: dict[str, Any] = {
            "model": "gpt-4o-mini",
            "temperature": 0.1,
            "max_tokens": 64,
            "stream": stream,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {"X-API-Key": f"bench-cache-{run_id}-{tenant_idx}"}
        tasks.append(("cache", payload, headers, delay))

    pii_templates = [
        "Send report to alice.smith@example.com with AWS key AKIAIOSFODNN7EXAMPLE.",
        "Verify PAN ABCDE1234F and phone +1-555-234-5678 for account update.",
        "Use Bearer tok_9K4mP8vQ2rT7wL3nZ6bC1yH and Aadhaar 2345 6789 0123.",
    ]
    for idx in range(60):
        tenant_idx = idx % 2
        stream = idx % 3 == 0
        payload = {
            "model": "gpt-4o-mini",
            "temperature": 0.7,
            "max_tokens": 64,
            "stream": stream,
            "messages": [{"role": "user", "content": pii_templates[idx % len(pii_templates)]}],
        }
        headers = {"X-API-Key": f"bench-pii-{run_id}-{tenant_idx}"}
        tasks.append(("pii", payload, headers, 0.01 * (idx // 10)))

    for idx in range(90):
        payload = {
            "model": "gpt-4o-mini",
            "max_tokens": 32,
            "stream": idx % 4 == 0,
            "messages": [{"role": "user", "content": f"Burst request number {idx}."}],
        }
        headers = {"X-API-Key": f"bench-burst-{run_id}"}
        tasks.append(("burst", payload, headers, 0.0))

    return tasks


def _print_summary_table(rows: list[tuple[str, str]]) -> None:
    key_width = max(len(k) for k, _ in rows) + 2
    val_width = max(len(v) for _, v in rows) + 2
    border = "+" + "-" * key_width + "+" + "-" * val_width + "+"
    print(border)
    print(f"| {'Metric'.ljust(key_width - 2)} | {'Value'.ljust(val_width - 2)} |")
    print(border)
    for key, value in rows:
        print(f"| {key.ljust(key_width - 2)} | {value.ljust(val_width - 2)} |")
    print(border)


async def run_benchmark(base_url: str | None, rpm_limit: int) -> int:
    run_id = uuid.uuid4().hex[:8]
    redis_prefix = f"fluxguard:bench:{run_id}"
    server: uvicorn.Server | None = None
    server_task: asyncio.Task[None] | None = None

    if base_url is None:
        port = _find_free_port()
        resolved_base_url = f"http://127.0.0.1:{port}"
        settings = Settings(
            UPSTREAM_BASE_URL=f"{resolved_base_url}/mock",
            REDIS_URL="redis://127.0.0.1:6379/0",
            DATABASE_URL="postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/fluxguard",
            DEFAULT_RPM_LIMIT=rpm_limit,
            DEFAULT_TPM_LIMIT=200000,
            DEFAULT_COMPLETION_RESERVATION=64,
            HTTP_MAX_CONNECTIONS=80,
            HTTP_MAX_KEEPALIVE_CONNECTIONS=40,
            RATE_LIMIT_KEY_PREFIX=redis_prefix,
            LOG_LEVEL="WARNING",
        )
        app = create_app(settings=settings)
        config = uvicorn.Config(
            app=app,
            host="127.0.0.1",
            port=port,
            log_level="warning",
        )
        server = uvicorn.Server(config)
        server_task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)
    else:
        resolved_base_url = base_url.rstrip("/")

    workload = _build_workload(run_id)
    burst_tasks = [item for item in workload if item[0] == "burst"]
    standard_tasks = [item for item in workload if item[0] != "burst"]
    results: list[RequestResult] = []
    saved_tokens_metric = 0
    burst_elapsed_seconds = 0.0
    standard_semaphore = asyncio.Semaphore(30)
    min_redis_tpm_balance = 0.0

    async def run_burst_batch(client: httpx.AsyncClient) -> list[RequestResult]:
        nonlocal burst_elapsed_seconds
        burst_start = time.perf_counter()
        burst_res = await asyncio.gather(
            *[
                _send_chat_request(client, group, payload, headers, delay)
                for group, payload, headers, delay in burst_tasks
            ]
        )
        burst_elapsed_seconds = time.perf_counter() - burst_start
        return burst_res

    try:
        async with (
            httpx.AsyncClient(
                base_url=resolved_base_url,
                limits=httpx.Limits(max_connections=80, max_keepalive_connections=40),
                timeout=httpx.Timeout(30.0),
            ) as main_client,
            httpx.AsyncClient(
                base_url=resolved_base_url,
                limits=httpx.Limits(max_connections=90, max_keepalive_connections=30),
                timeout=httpx.Timeout(30.0),
            ) as burst_client,
        ):
            wall_start = time.perf_counter()
            burst_results_list, standard_results_list = await asyncio.gather(
                run_burst_batch(burst_client),
                asyncio.gather(
                    *[
                        _send_chat_request(
                            main_client,
                            group,
                            payload,
                            headers,
                            delay,
                            semaphore=standard_semaphore,
                        )
                        for group, payload, headers, delay in standard_tasks
                    ]
                ),
            )
            results = [*burst_results_list, *standard_results_list]
            wall_seconds = time.perf_counter() - wall_start

            metrics_response = await main_client.get("/metrics")
            if metrics_response.status_code == 200:
                saved_tokens_metric = _parse_saved_tokens_from_metrics(metrics_response.text)
    finally:
        if server is not None and server_task is not None:
            server.should_exit = True
            await server_task
        redis_client = aioredis.from_url(
            "redis://127.0.0.1:6379/0",
            encoding="utf-8",
            decode_responses=False,
        )
        try:
            pattern = f"*{run_id}*"
            keys = await redis_client.keys(pattern)
            balances: list[float] = []
            for key in keys:
                raw_tpm = await redis_client.hget(key, "tpm_tokens")
                if raw_tpm is not None:
                    balances.append(
                        float(raw_tpm.decode("utf-8") if isinstance(raw_tpm, bytes) else raw_tpm)
                    )
            if balances:
                min_redis_tpm_balance = min(balances)
            if keys:
                await redis_client.delete(*keys)
        finally:
            await redis_client.aclose()

    exceptions_count = sum(1 for item in results if item.exception_error is not None)
    rps = len(results) / wall_seconds if wall_seconds > 0.0 else 0.0

    overall_latencies = [item.latency_ms for item in results]
    cache_results = [item for item in results if item.group == "cache"]
    cache_hits = [item for item in cache_results if item.cache_status == "HIT"]
    cache_misses = [item for item in cache_results if item.cache_status == "MISS"]
    cache_hit_rate = (len(cache_hits) / len(cache_results) * 100.0) if cache_results else 0.0

    streaming_count = sum(1 for item in results if item.stream)
    non_streaming_count = len(results) - streaming_count

    pii_results = [item for item in results if item.group == "pii"]
    pii_redactions = sum(item.redacted_count for item in pii_results)

    burst_results = [item for item in results if item.group == "burst"]
    burst_ok = sum(1 for item in burst_results if item.status_code == 200)
    burst_429 = sum(1 for item in burst_results if item.status_code == 429)
    allowed_with_refill = rpm_limit + math.floor(rpm_limit * burst_elapsed_seconds / 60.0)
    zero_race_leak = burst_ok <= allowed_with_refill and burst_429 >= (
        len(burst_results) - allowed_with_refill
    )

    observed_remaining = [
        item.remaining_tokens for item in results if item.remaining_tokens is not None
    ]
    min_observed_remaining = min(observed_remaining) if observed_remaining else 0
    zero_negative_balances = min_observed_remaining >= 0 and min_redis_tpm_balance >= 0.0

    summary_rows: list[tuple[str, str]] = [
        ("Total Concurrent Requests", f"{len(results)} ({streaming_count} SSE, {non_streaming_count} JSON)"),
        ("Total Wall Time / Throughput", f"{wall_seconds:.2f} s / {rps:.1f} RPS"),
        ("Overall Latency p50/p95/p99", _format_percentiles(overall_latencies)),
        ("Cache HIT Latency p50/p95/p99", _format_percentiles([x.latency_ms for x in cache_hits])),
        ("Cache MISS Latency p50/p95/p99", _format_percentiles([x.latency_ms for x in cache_misses])),
        ("Cache Hits / Eligible", f"{len(cache_hits)} / {len(cache_results)} ({cache_hit_rate:.1f}%)"),
        ("Total Tokens Saved", f"{saved_tokens_metric}"),
        ("PII Entities Scrubbed", f"{pii_redactions} across {len(pii_results)} requests"),
        ("Burst Allowed / 429 Blocked", f"{burst_ok} / {burst_429} (RPM limit {rpm_limit})"),
        ("Unhandled Exceptions", f"{exceptions_count}"),
        ("Zero Negative Bucket Balances", "PASS" if zero_negative_balances else "FAIL"),
        ("Zero Token-Bucket Race Leaks", "PASS" if zero_race_leak else "FAIL"),
    ]
    _print_summary_table(summary_rows)

    passed = exceptions_count == 0 and zero_negative_balances and zero_race_leak
    return 0 if passed else 1


def main() -> int:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="FluxGuard async concurrency stress benchmark")
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--rpm-limit", type=int, default=60)
    args = parser.parse_args()
    return asyncio.run(run_benchmark(base_url=args.base_url, rpm_limit=args.rpm_limit))


if __name__ == "__main__":
    raise SystemExit(main())
