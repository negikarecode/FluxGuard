from fastapi import APIRouter, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from fluxguard.circuit_breaker import CircuitState

router = APIRouter(tags=["metrics"])

REQUESTS_TOTAL: Counter = Counter(
    "fluxguard_requests_total",
    "Total number of requests processed by FluxGuard",
    labelnames=("tenant", "model", "cache_status", "http_status"),
)

TOKENS_PROCESSED_TOTAL: Counter = Counter(
    "fluxguard_tokens_processed_total",
    "Total number of LLM tokens processed or saved by FluxGuard",
    labelnames=("tenant", "model", "direction"),
)

PII_REDACTIONS_TOTAL: Counter = Counter(
    "fluxguard_pii_redactions_total",
    "Total number of PII and secret entities redacted by FluxGuard",
    labelnames=("entity_type",),
)

CIRCUIT_BREAKER_STATE: Gauge = Gauge(
    "fluxguard_circuit_breaker_state",
    "Current circuit breaker state per upstream route (0=CLOSED, 1=HALF_OPEN, 2=OPEN)",
    labelnames=("upstream_route",),
)

UPSTREAM_LATENCY_SECONDS: Histogram = Histogram(
    "fluxguard_upstream_latency_seconds",
    "Upstream LLM request latency in seconds",
)

_CIRCUIT_STATE_VALUES: dict[CircuitState, float] = {
    CircuitState.CLOSED: 0.0,
    CircuitState.HALF_OPEN: 1.0,
    CircuitState.OPEN: 2.0,
}


def record_request(
    tenant: str,
    model: str,
    cache_status: str,
    http_status: int,
) -> None:
    REQUESTS_TOTAL.labels(
        tenant=tenant,
        model=model,
        cache_status=cache_status,
        http_status=str(http_status),
    ).inc()


def record_tokens(
    tenant: str,
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    saved_tokens: int = 0,
) -> None:
    if prompt_tokens > 0:
        TOKENS_PROCESSED_TOTAL.labels(
            tenant=tenant,
            model=model,
            direction="prompt",
        ).inc(prompt_tokens)
    if completion_tokens > 0:
        TOKENS_PROCESSED_TOTAL.labels(
            tenant=tenant,
            model=model,
            direction="completion",
        ).inc(completion_tokens)
    if saved_tokens > 0:
        TOKENS_PROCESSED_TOTAL.labels(
            tenant=tenant,
            model=model,
            direction="saved",
        ).inc(saved_tokens)


def record_redactions(entity_types: list[str]) -> None:
    for entity_type in entity_types:
        PII_REDACTIONS_TOTAL.labels(entity_type=entity_type).inc()


def record_circuit_state(upstream_route: str, state: CircuitState) -> None:
    CIRCUIT_BREAKER_STATE.labels(upstream_route=upstream_route).set(
        _CIRCUIT_STATE_VALUES[state]
    )


def observe_upstream_latency(latency_seconds: float) -> None:
    if latency_seconds >= 0.0:
        UPSTREAM_LATENCY_SECONDS.observe(latency_seconds)


@router.get("/metrics")
async def prometheus_metrics() -> Response:
    payload = generate_latest(REGISTRY)
    return Response(content=payload, media_type=CONTENT_TYPE_LATEST)
