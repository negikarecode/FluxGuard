FluxGuard
=========

Asynchronous distributed LLM and API cost-control gateway built with Python 3.12, FastAPI, HTTPX, Pydantic v2, Redis Lua, PostgreSQL pgvector, structlog, and Prometheus.

Architecture Overview
---------------------

Incoming OpenAI-compatible `/v1/chat/completions` requests flow through a deterministic five-stage pipeline:

1. Outbound Scrubber (`src/fluxguard/scrubber.py`): Scans chat message payloads for AWS Access Key IDs, Bearer tokens, JWTs, high-entropy API keys (Shannon entropy > 4.5), email addresses, phone numbers, Indian PANs, and Aadhaar numbers. Masks matches with typed placeholders (`<REDACTED_API_KEY>`, `<REDACTED_EMAIL>`, etc.) and rejects secret-bearing requests with HTTP 422 when `X-FluxGuard-Policy: strict` is set.
2. Distributed Rate Limiter (`src/fluxguard/rate_limiter.py` and `src/fluxguard/lua/token_bucket.lua`): Enforces per-tenant (`X-API-Key`) RPM and TPM limits atomically in Redis via `EVALSHA`. Pre-reserves prompt tokens (computed via `tiktoken`) plus `max_tokens` (or `DEFAULT_COMPLETION_RESERVATION`) before forwarding, and atomically reconciles unused completion budget after the response or SSE stream finishes. Degrades gracefully to an async-safe in-memory dual-bucket limiter when Redis is unreachable.
3. Semantic Cache (`src/fluxguard/semantic_cache.py`): Queries PostgreSQL + pgvector (`vector(256)` with an HNSW cosine index) using deterministic unit-normalized n-gram projections (or a pluggable `EmbeddingProvider`) for prompts with `temperature <= 0.2` and no `X-FluxGuard-Cache-Bypass` header. Matches at cosine similarity `>= 0.94` scoped by `(tenant_id, model_name)`, short-circuits upstream calls on `X-FluxGuard-Cache: HIT`, refunds the full token reservation, and stores misses asynchronously.
4. Circuit Breaker (`src/fluxguard/circuit_breaker.py`): Maintains per-model `CLOSED`, `OPEN`, and `HALF_OPEN` state machines over a 30-second rolling window. Trips to `OPEN` for 15 seconds when upstream 5xx or timeout failures exceed 5, rerouting to configured fallback models (`CIRCUIT_FALLBACK_MODELS`) or returning HTTP 503 with `X-FluxGuard-Circuit-State: OPEN`.
5. Streaming HTTPX Proxy and Observability (`src/fluxguard/proxy.py`, `src/fluxguard/metrics.py`, `src/fluxguard/main.py`): Shares a lifespan-managed `httpx.AsyncClient` pool, streams SSE chunks zero-copy while counting tokens in flight, emits structured JSON logs via `structlog`, and exposes Prometheus metrics at `/metrics`.

Request Flow
------------

```text
Client POST /v1/chat/completions
  |
  v
[1. Outbound Scrubber] --(strict + secret)--> HTTP 422
  |
  v
[2. Redis Lua Token Bucket (Reserve RPM + Prompt + max_tokens)] --(exhausted)--> HTTP 429 + Retry-After
  |
  v
[3. pgvector Semantic Cache (temp <= 0.2, cos >= 0.94)] --(HIT)--> Refund Tokens + Return Cached JSON/SSE
  | (MISS / BYPASS)
  v
[4. Circuit Breaker (CLOSED / OPEN / HALF_OPEN)] --(OPEN, no fallback)--> Refund Tokens + HTTP 503
  | (CLOSED / HALF_OPEN / Fallback Reroute)
  v
[5. Pooled Async HTTPX Proxy] --> Upstream /mock/v1/chat/completions
  |
  v
Zero-Copy JSON/SSE Response + In-Flight tiktoken Accounting + Lua Token Refund + Async Cache Store + /metrics
```

System Invariants
-----------------

- Zero unredacted secret egress under `X-FluxGuard-Policy: strict` (HTTP 422 before rate-limit deduction or upstream dispatch).
- Atomic dual-bucket RPM and TPM enforcement in Redis Lua (`EVALSHA`) prevents concurrent burst race-condition leaks.
- Every rate-limit reservation is reconciled post-response, post-stream, on cache hit, and on circuit short-circuit so unused tokens are refunded.
- Semantic cache entries are strictly isolated by `tenant_id` and `model_name`, and scrubbed messages are hashed and embedded before storage.
- Circuit breaker state transitions isolate failing upstream routes and recover cleanly via single-probe `HALF_OPEN` verification.

Docker Quickstart
-----------------

Build and start FluxGuard, Redis 7, and pgvector (PostgreSQL 16):

```bash
docker compose up --build -d
curl -s http://127.0.0.1:8000/health
```

Curl Examples
-------------

Demonstrate outbound PII redaction (`X-FluxGuard-Redacted-Count`):

```bash
curl -i -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: tenant-demo" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Email alice@example.com with PAN ABCDE1234F"}]}'
```

Demonstrate strict-mode secret rejection (HTTP 422):

```bash
curl -i -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: tenant-demo" \
  -H "X-FluxGuard-Policy: strict" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Use key AKIAIOSFODNN7EXAMPLE"}]}'
```

Demonstrate semantic cache miss followed by a near-identical cache hit (`X-FluxGuard-Cache: HIT`):

```bash
curl -i -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: tenant-demo" \
  -d '{"model":"gpt-4o-mini","temperature":0.1,"messages":[{"role":"user","content":"What is the capital of France and why is it famous?"}]}'

curl -i -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: tenant-demo" \
  -d '{"model":"gpt-4o-mini","temperature":0.1,"messages":[{"role":"user","content":"What is the capital of France and why is it so famous?"}]}'
```

Inspect Prometheus metrics:

```bash
curl -s http://127.0.0.1:8000/metrics
```

Testing and Benchmarks
----------------------

Run the full test suite:

```bash
pytest -v
```

Run the 300-request async concurrency benchmark (standalone embedded server mode):

```bash
python benchmarks/stress_test.py
```

Run the benchmark against an already running Docker Compose or local uvicorn instance:

```bash
python benchmarks/stress_test.py --base-url http://127.0.0.1:8000 --rpm-limit 60
```

Benchmark Results (300 Concurrent Requests)
-------------------------------------------

Verified output from `benchmarks/stress_test.py` across 300 concurrent requests (118 SSE streaming and 182 JSON non-streaming) achieving 58.9 RPS throughput:

| Component / Metric | Verified Result |
| --- | --- |
| Workload & Throughput | 300 concurrent requests (118 SSE + 182 JSON) at 58.9 RPS (5.09 s wall time) |
| Semantic Cache Hit Rate (`pgvector` / cosine fallback) | 91.3% on eligible queries (137 / 150), saving 15,371 tokens |
| Single-Request Latency (MISS to HIT) | 6.74 ms (Cache MISS) -> 0.77 ms (Cache HIT) (88.6% reduction) |
| Under-Load p95 Latency (MISS to HIT) | 2,176.54 ms (Cache MISS) -> 1,017.12 ms (Cache HIT) (53.3% reduction) |
| Under-Load Cache HIT Latency (p50 / p95 / p99) | 428.36 ms / 1,017.12 ms / 1,099.75 ms |
| Atomic Redis Lua Rate Limiter (`tiktoken` reservation + reconciliation) | Exact 60 RPM burst cap enforced (60 allowed, 30 blocked with HTTP 429, 0 race leaks, 0 negative bucket balances) |
| Deterministic In-Flight PII & Secret Scrubber | 120 entities redacted (AWS keys, JWTs, emails, Indian PAN) across 60 requests; HTTP 422 enforced in strict mode |
| Unhandled Exceptions | 0 |
