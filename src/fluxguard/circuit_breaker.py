import asyncio
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

import structlog

logger: structlog.stdlib.BoundLogger = structlog.get_logger("fluxguard.circuit_breaker")


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


@dataclass(frozen=True, slots=True)
class RouteDecision:
    allowed: bool
    state: CircuitState
    effective_model: str
    rerouted: bool


@dataclass(slots=True)
class _RouteState:
    state: CircuitState = CircuitState.CLOSED
    failures: deque[float] = field(default_factory=deque)
    opened_at: float = 0.0
    half_open_in_flight: bool = False


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 5,
        window_seconds: float = 30.0,
        recovery_seconds: float = 15.0,
        fallback_models: dict[str, str] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._failure_threshold: int = max(1, failure_threshold)
        self._window_seconds: float = max(0.1, window_seconds)
        self._recovery_seconds: float = max(0.1, recovery_seconds)
        self._fallback_models: dict[str, str] = dict(fallback_models or {})
        self._clock: Callable[[], float] = clock or time.monotonic
        self._routes: dict[str, _RouteState] = {}
        self._lock: asyncio.Lock = asyncio.Lock()

    def _get_or_create(self, model: str) -> _RouteState:
        route = self._routes.get(model)
        if route is None:
            route = _RouteState()
            self._routes[model] = route
        return route

    def _prune_window(self, route: _RouteState, now: float) -> None:
        cutoff = now - self._window_seconds
        while route.failures and route.failures[0] < cutoff:
            route.failures.popleft()

    def _is_fallback_available(self, fallback_model: str, now: float) -> bool:
        fb_route = self._routes.get(fallback_model)
        if fb_route is None:
            return True
        if fb_route.state == CircuitState.CLOSED:
            return True
        if fb_route.state == CircuitState.OPEN:
            return (now - fb_route.opened_at) >= self._recovery_seconds
        return not fb_route.half_open_in_flight

    async def acquire(self, model: str) -> RouteDecision:
        async with self._lock:
            now = self._clock()
            route = self._get_or_create(model)

            if route.state == CircuitState.CLOSED:
                self._prune_window(route, now)
                return RouteDecision(
                    allowed=True,
                    state=CircuitState.CLOSED,
                    effective_model=model,
                    rerouted=False,
                )

            if route.state == CircuitState.OPEN:
                if (now - route.opened_at) >= self._recovery_seconds:
                    route.state = CircuitState.HALF_OPEN
                    route.half_open_in_flight = True
                    logger.info("circuit_half_open", model=model)
                    return RouteDecision(
                        allowed=True,
                        state=CircuitState.HALF_OPEN,
                        effective_model=model,
                        rerouted=False,
                    )

                fallback_model = self._fallback_models.get(model)
                if (
                    fallback_model
                    and fallback_model != model
                    and self._is_fallback_available(fallback_model, now)
                ):
                    logger.warning(
                        "circuit_rerouted_to_fallback",
                        model=model,
                        fallback_model=fallback_model,
                    )
                    return RouteDecision(
                        allowed=True,
                        state=CircuitState.OPEN,
                        effective_model=fallback_model,
                        rerouted=True,
                    )

                return RouteDecision(
                    allowed=False,
                    state=CircuitState.OPEN,
                    effective_model=model,
                    rerouted=False,
                )

            if not route.half_open_in_flight:
                route.half_open_in_flight = True
                return RouteDecision(
                    allowed=True,
                    state=CircuitState.HALF_OPEN,
                    effective_model=model,
                    rerouted=False,
                )

            fallback_model = self._fallback_models.get(model)
            if (
                fallback_model
                and fallback_model != model
                and self._is_fallback_available(fallback_model, now)
            ):
                return RouteDecision(
                    allowed=True,
                    state=CircuitState.HALF_OPEN,
                    effective_model=fallback_model,
                    rerouted=True,
                )

            return RouteDecision(
                allowed=False,
                state=CircuitState.OPEN,
                effective_model=model,
                rerouted=False,
            )

    async def record_success(self, model: str) -> CircuitState:
        async with self._lock:
            route = self._get_or_create(model)
            previous = route.state
            route.failures.clear()
            route.half_open_in_flight = False
            route.state = CircuitState.CLOSED
            if previous != CircuitState.CLOSED:
                logger.info(
                    "circuit_closed",
                    model=model,
                    previous_state=previous.value,
                )
            return route.state

    async def record_failure(self, model: str) -> CircuitState:
        async with self._lock:
            now = self._clock()
            route = self._get_or_create(model)

            if route.state == CircuitState.HALF_OPEN:
                route.state = CircuitState.OPEN
                route.opened_at = now
                route.half_open_in_flight = False
                logger.warning("circuit_reopened", model=model)
                return route.state

            if route.state == CircuitState.OPEN:
                return route.state

            self._prune_window(route, now)
            route.failures.append(now)
            if len(route.failures) > self._failure_threshold:
                route.state = CircuitState.OPEN
                route.opened_at = now
                logger.warning(
                    "circuit_opened",
                    model=model,
                    failure_count=len(route.failures),
                )
            return route.state

    async def get_state(self, model: str) -> CircuitState:
        async with self._lock:
            route = self._get_or_create(model)
            if (
                route.state == CircuitState.OPEN
                and (self._clock() - route.opened_at) >= self._recovery_seconds
            ):
                return CircuitState.HALF_OPEN
            return route.state
