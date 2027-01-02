"""Bounded, content-free request and prediction-stage telemetry.

The model service handles health information. Only the fixed route and stage
names below, HTTP method and status are recorded. Request bodies, query strings,
exception messages and baggage are never passed to the telemetry SDK.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.trace import SpanKind, Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from prometheus_client import Counter, Gauge, Histogram, start_http_server

_ROUTES = {
    "/predict": "/predict",
    "/predict/followup": "/predict/followup",
    "/map-symptoms": "/map-symptoms",
    "/red-flags/check": "/red-flags/check",
}
_METRIC_ROUTES = tuple(
    dict.fromkeys((*_ROUTES.values(), "/diseases/{name}", "unmatched"))
)
_METHODS = ("GET", "POST", "OTHER")
_STATUS_CLASSES = ("1xx", "2xx", "3xx", "4xx", "5xx")
_DEPLOYMENT_ENVIRONMENTS = frozenset({"development", "production", "local"})
_STAGES = frozenset(
    {"parsing", "extraction", "negation", "linking", "classification", "enrichment"}
)
_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 90)
_REQUESTS = Counter(
    "prediction_http_requests", "Model HTTP requests", ("method", "route", "status")
)
_REQUEST_DURATION = Histogram(
    "prediction_http_request_duration_seconds",
    "Model HTTP request duration",
    ("method", "route"),
    buckets=_BUCKETS,
)
_STAGE_DURATION = Histogram(
    "prediction_stage_duration_seconds",
    "Prediction stage duration",
    ("stage",),
    buckets=_BUCKETS,
)
_STAGE_FAILURES = Counter(
    "prediction_stage_failures", "Prediction stage failures", ("stage",)
)
_TELEMETRY_READY = Gauge(
    "prediction_telemetry_ready",
    "Indicates that bounded prediction telemetry is initialized",
)
_TELEMETRY_READY.set(1)
_READINESS_FAILURES = Counter(
    "prediction_readiness_failures",
    "Failed prediction model readiness checks",
)
for _stage in _STAGES:
    _STAGE_DURATION.labels(stage=_stage)
    _STAGE_FAILURES.labels(stage=_stage)
for _method in _METHODS:
    for _route in _METRIC_ROUTES:
        _REQUEST_DURATION.labels(method=_method, route=_route)
        for _status in _STATUS_CLASSES:
            _REQUESTS.labels(method=_method, route=_route, status=_status)
_LOGGER = logging.getLogger("uvicorn.error")
_PACKAGE_DIR = Path(__file__).resolve().parent
_READINESS_FAILURE_KEY = "prediction.observability.readiness_failure"
_MODEL_FAILURE_KEY = "prediction.observability.model_failure"
_SAFE_EXCEPTION_TYPES = frozenset(
    {
        "ArithmeticError",
        "AssertionError",
        "AttributeError",
        "ConnectionError",
        "Exception",
        "ExceptionGroup",
        "FileNotFoundError",
        "ImportError",
        "KeyError",
        "LookupError",
        "ModuleNotFoundError",
        "NotImplementedError",
        "OSError",
        "PermissionError",
        "RuntimeError",
        "TimeoutError",
        "TypeError",
        "ValueError",
    }
)
_MAX_LOG_DURATION_MS = 999_999_999


def _safe_duration_ms(elapsed_seconds: float) -> int:
    """Return a non-negative, bounded duration value for request logs."""
    elapsed_ms = elapsed_seconds * 1000
    if math.isnan(elapsed_ms) or elapsed_ms < 0:
        return 0
    if math.isinf(elapsed_ms):
        return _MAX_LOG_DURATION_MS if elapsed_ms > 0 else 0
    return min(int(elapsed_ms), _MAX_LOG_DURATION_MS)


def _trace_resource() -> Resource:
    """Return trace identity fields with a bounded deployment environment."""
    environment = os.getenv("DEPLOYMENT_ENVIRONMENT", "local")
    if environment not in _DEPLOYMENT_ENVIRONMENTS:
        environment = "unknown"
    return Resource.create(
        {
            "service.name": "ai",
            "deployment.environment.name": environment,
        }
    )


def _safe_http_status(status: object) -> int:
    """Return a valid HTTP status for telemetry, treating invalid values as 500."""
    if type(status) is int and 100 <= status <= 599:
        return status
    return 500


def _status_class(status: object) -> str:
    """Map every internal status value to one of the five bounded HTTP classes."""
    return f"{_safe_http_status(status) // 100}xx"


def _safe_error_location(tb: TracebackType | None) -> str:
    location = "external"
    while tb is not None:
        try:
            source = Path(tb.tb_frame.f_code.co_filename).resolve()
            relative = source.relative_to(_PACKAGE_DIR)
            if (
                source.is_file()
                and relative.suffix == ".py"
                and source != Path(__file__).resolve()
            ):
                location = f"{relative.as_posix()}:{tb.tb_lineno}"
        except (OSError, RuntimeError, ValueError):
            pass
        tb = tb.tb_next
    return location


def _safe_exception_type(error_type) -> str:
    name = error_type.__name__ if error_type is not None else "UnexpectedError"
    if name not in _SAFE_EXCEPTION_TYPES:
        return "UnexpectedError"
    return name


def _safe_error_details(error_type, tb: TracebackType | None) -> tuple[str, str]:
    return _safe_exception_type(error_type), _safe_error_location(tb)


def record_readiness_failure(scope: dict, error: Exception) -> None:
    """Store bounded readiness diagnostics for the request completion log."""
    scope[_READINESS_FAILURE_KEY] = _safe_error_details(
        type(error), error.__traceback__
    )


def record_model_failure(scope: dict, error: Exception) -> None:
    """Store bounded model setup diagnostics for the request completion log."""
    scope[_MODEL_FAILURE_KEY] = _safe_error_details(type(error), error.__traceback__)


class _SafeServerErrorFilter(logging.Filter):
    """Keep Uvicorn error type/location without exception text or traceback."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.exc_info:
            error_type, _, tb = record.exc_info
            record.msg = "ASGI operation failed type=%s location=%s"
            record.args = _safe_error_details(error_type, tb)
            record.exc_info = None
            record.exc_text = None
            record.stack_info = None
        return True


class _DropRawServerLogs(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return False


def _protect_server_logs() -> None:
    if not any(isinstance(item, _SafeServerErrorFilter) for item in _LOGGER.filters):
        _LOGGER.addFilter(_SafeServerErrorFilter())
    # Uvicorn can emit raw request paths and queries in access logs and in its
    # TRACE-level ASGI logger. Protect both even with manual server options.
    for name in ("uvicorn.access", "uvicorn.asgi"):
        logger = logging.getLogger(name)
        if not any(isinstance(item, _DropRawServerLogs) for item in logger.filters):
            logger.addFilter(_DropRawServerLogs())


_protect_server_logs()


def _exemplar() -> dict[str, str] | None:
    span = trace.get_current_span()
    context = span.get_span_context()
    if span.is_recording() and context.is_valid and context.trace_flags.sampled:
        return {"trace_id": f"{context.trace_id:032x}"}
    return None


@contextmanager
def stage(name: str) -> Iterator[None]:
    """Measure a named stage even when tracing is disabled or not sampled."""
    if name not in _STAGES:
        raise ValueError("Unknown prediction stage")
    started = time.perf_counter()
    with trace.get_tracer(__name__).start_as_current_span(
        name, record_exception=False, set_status_on_exception=False
    ) as span:
        try:
            yield
        except Exception as error:
            _STAGE_FAILURES.labels(stage=name).inc()
            exception_type, location = _safe_error_details(
                type(error), error.__traceback__
            )
            span.set_attribute("error.type", exception_type)
            span.set_attribute("exception.type", exception_type)
            span.set_attribute("exception.location", location)
            span.set_status(Status(StatusCode.ERROR))
            raise
        finally:
            _STAGE_DURATION.labels(stage=name).observe(
                time.perf_counter() - started, exemplar=_exemplar()
            )


class ObservabilityMiddleware:
    """Create a single server span without recording untrusted request data."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":

            async def safe_lifespan_send(message):
                if message["type"] in {
                    "lifespan.startup.failed",
                    "lifespan.shutdown.failed",
                }:
                    message = dict(message, message="ASGI lifecycle failed")
                await send(message)

            await self.app(scope, receive, safe_lifespan_send)
            return
        if scope["type"] != "http" or scope["path"] == "/health":
            await self.app(scope, receive, send)
            return

        if scope["path"] == "/ready":
            status = 200

            async def send_with_readiness_status(message):
                nonlocal status
                if message["type"] == "http.response.start":
                    status = _safe_http_status(message["status"])
                await send(message)

            try:
                await self.app(scope, receive, send_with_readiness_status)
            except Exception as error:
                _READINESS_FAILURES.inc()
                # If the handler failed before returning a response, record a
                # server error status. A response that already began with a
                # 5xx keeps its actual status.
                status = max(status, 500)
                name, location = _safe_error_details(type(error), error.__traceback__)
                _LOGGER.error(
                    "readiness check failed route=/ready status=%s "
                    "error_category=readiness_handler_failed error_type=%s "
                    "error_location=%s",
                    status,
                    name,
                    location,
                )
                raise
            if status >= 500:
                _READINESS_FAILURES.inc()
                details = scope.pop(_READINESS_FAILURE_KEY, None)
                if details is None:
                    details = scope.pop(_MODEL_FAILURE_KEY, None)
                if details is None:
                    _LOGGER.error(
                        "readiness check failed route=/ready status=%s "
                        "error_category=prediction_models_not_ready",
                        status,
                    )
                else:
                    name, location = details
                    _LOGGER.error(
                        "readiness check failed route=/ready status=%s "
                        "error_category=prediction_models_not_ready error_type=%s "
                        "error_location=%s",
                        status,
                        name,
                        location,
                    )
            elif status >= 400:
                # A rejected probe is useful context, but it does not mean the
                # model service itself is unhealthy and must not page as ERROR.
                _LOGGER.info(
                    "readiness check failed route=/ready status=%s "
                    "error_category=client_rejected",
                    status,
                )
            return

        path = scope["path"]
        route = _ROUTES.get(
            path, "/diseases/{name}" if path.startswith("/diseases/") else "unmatched"
        )
        method = scope["method"] if scope["method"] in {"GET", "POST"} else "OTHER"
        traceparent = next(
            (
                value.decode("latin1")
                for key, value in scope["headers"]
                if key.lower() == b"traceparent"
            ),
            "",
        )
        parent = TraceContextTextMapPropagator().extract({"traceparent": traceparent})
        started = time.perf_counter()
        status = 500

        async def send_with_status(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = _safe_http_status(message["status"])
            await send(message)

        with trace.get_tracer(__name__).start_as_current_span(
            f"{method} {route}",
            context=parent,
            kind=SpanKind.SERVER,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            span.set_attribute("http.request.method", method)
            span.set_attribute("http.route", route)
            failed = False
            diagnostics = ""
            try:
                await self.app(scope, receive, send_with_status)
            except Exception as error:
                failed = True
                name, location = _safe_error_details(type(error), error.__traceback__)
                span.set_attribute("exception.type", name)
                span.set_attribute("exception.location", location)
                diagnostics = f" error_type={name} error_location={location}"
                raise
            finally:
                span.set_attribute("http.response.status_code", status)
                is_error = status >= 500 or failed
                if is_error:
                    span.set_status(Status(StatusCode.ERROR))
                    if status >= 500:
                        # The HTTP status is a bounded, useful error category
                        # for server spans. Keep exception details on their
                        # separate safe attributes when a handler raised.
                        span.set_attribute("error.type", str(status))
                    model_failure = scope.pop(_MODEL_FAILURE_KEY, None)
                    if model_failure is not None and status >= 500:
                        name, location = model_failure
                        span.set_attribute("exception.type", name)
                        span.set_attribute("exception.location", location)
                        span.set_attribute("error.category", "model_not_configured")
                        diagnostics = (
                            " error_category=model_not_configured"
                            f" error_type={name} error_location={location}"
                        )
                    elif not diagnostics:
                        # The middleware cannot distinguish an HTTPException from a
                        # handler that returns a 5xx response directly.
                        diagnostics = " error_category=handled_server_error"
                        span.set_attribute("error.category", "handled_server_error")
                _REQUESTS.labels(
                    method=method, route=route, status=_status_class(status)
                ).inc()
                elapsed_seconds = max(time.perf_counter() - started, 0.0)
                duration_ms = _safe_duration_ms(elapsed_seconds)
                _REQUEST_DURATION.labels(method=method, route=route).observe(
                    elapsed_seconds, exemplar=_exemplar()
                )
                context = span.get_span_context()
                if (
                    span.is_recording()
                    and context.is_valid
                    and context.trace_flags.sampled
                ):
                    log = _LOGGER.error if is_error else _LOGGER.info
                    log(
                        "request completed method=%s route=%s status=%s error=%s duration_ms=%s%s trace_id=%032x span_id=%016x",
                        method,
                        route,
                        status,
                        str(is_error).lower(),
                        duration_ms,
                        diagnostics,
                        context.trace_id,
                        context.span_id,
                    )
                else:
                    log = _LOGGER.error if is_error else _LOGGER.info
                    log(
                        "request completed method=%s route=%s status=%s error=%s duration_ms=%s%s",
                        method,
                        route,
                        status,
                        str(is_error).lower(),
                        duration_ms,
                        diagnostics,
                    )


def start_observability():
    """Start optional private listeners and a bounded asynchronous exporter."""
    provider = None
    if os.getenv("TRACING_ENABLED", "false").lower() == "true":
        rate = float(os.getenv("TRACING_SAMPLE_RATE", "0.1"))
        if not 0 <= rate <= 1:
            raise ValueError("TRACING_SAMPLE_RATE must be between 0 and 1")
        provider = TracerProvider(
            sampler=ParentBased(TraceIdRatioBased(rate)),
            resource=_trace_resource(),
        )
        exporter = OTLPSpanExporter(
            endpoint=os.getenv("TRACING_ENDPOINT", "http://localhost:4318/v1/traces"),
            timeout=3,
        )
        provider.add_span_processor(
            BatchSpanProcessor(
                exporter,
                max_queue_size=512,
                max_export_batch_size=128,
                schedule_delay_millis=5000,
                export_timeout_millis=3000,
            )
        )
        trace.set_tracer_provider(provider)

    metrics_port = int(os.getenv("METRICS_PORT", "0"))
    server = (
        start_http_server(metrics_port, addr="0.0.0.0")[0] if metrics_port else None
    )
    return provider, server


def stop_observability(provider, server):
    if server is not None:
        server.shutdown()
        server.server_close()
    if provider is not None:
        provider.shutdown()
