from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi import FastAPI, HTTPException, Response
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from prediction_service import observability
from prediction_service.vocabulary import normalise_symptom


def test_safe_duration_ms_is_non_negative_and_bounded():
    assert observability._safe_duration_ms(0.0129) == 12
    assert observability._safe_duration_ms(-1) == 0
    assert observability._safe_duration_ms(float("nan")) == 0
    assert observability._safe_duration_ms(float("inf")) == 999_999_999
    assert observability._safe_duration_ms(1_000_000) == 999_999_999


@pytest.mark.parametrize(
    ("environment", "expected_environment"),
    [
        (None, "local"),
        ("development", "development"),
        ("production", "production"),
        ("local", "local"),
        ("staging", "unknown"),
        ("", "unknown"),
    ],
)
def test_trace_resource_uses_bounded_service_and_environment(
    monkeypatch, environment, expected_environment
):
    if environment is None:
        monkeypatch.delenv("DEPLOYMENT_ENVIRONMENT", raising=False)
    else:
        monkeypatch.setenv("DEPLOYMENT_ENVIRONMENT", environment)

    attributes = observability._trace_resource().attributes

    assert attributes["service.name"] == "ai"
    assert attributes["deployment.environment.name"] == expected_environment


def _app(
    *, readiness_failure=False, readiness_status=None, readiness_handler_error=False
):
    app = FastAPI()
    app.add_middleware(observability.ObservabilityMiddleware)

    @app.post("/predict")
    def predict():
        with observability.stage("parsing"):
            return {"result": "ok"}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        if readiness_handler_error:
            return normalise_symptom(None)
        if readiness_failure:
            raise HTTPException(status_code=503, detail="private-canary-detail")
        if readiness_status is not None:
            return Response(status_code=readiness_status)
        return {"status": "ready"}

    @app.get("/error")
    def error():
        with observability.stage("classification"):
            return normalise_symptom(None)

    @app.get("/handled-error")
    def handled_error():
        raise HTTPException(status_code=503, detail="private-canary-detail")

    @app.get("/invalid-status")
    def invalid_status():
        return Response(status_code=600)

    @app.get("/returned-server-error")
    def returned_server_error():
        return Response(status_code=503)

    return app


def test_parent_and_stages_exclude_sensitive_data(monkeypatch, caplog):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(observability.trace, "get_tracer", provider.get_tracer)
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    headers = {
        "traceparent": "00-11111111111111111111111111111111-2222222222222222-01",
        "tracestate": "private=canary",
        "baggage": "private=canary",
    }
    client = TestClient(_app(), raise_server_exceptions=False)
    response = client.post(
        "/predict?private=canary", content="private-canary-body", headers=headers
    )
    assert response.status_code == 200
    spans = exporter.get_finished_spans()
    server = next(span for span in spans if span.name == "POST /predict")
    child = next(span for span in spans if span.name == "parsing")
    assert server.context.trace_id == int("11" * 16, 16)
    assert server.parent.span_id == int("22" * 8, 16)
    assert child.parent.span_id == server.context.span_id
    assert all("exception.type" not in span.attributes for span in spans)
    assert all("canary" not in str(span.to_json()) for span in spans)
    assert "canary" not in caplog.text
    assert "trace_id=11111111111111111111111111111111" in caplog.text

    exporter.clear()
    assert client.get("/error?private=canary", headers=headers).status_code == 500
    error_spans = exporter.get_finished_spans()
    assert {span.name for span in error_spans} == {
        "GET unmatched",
        "classification",
    }
    assert all(
        span.attributes["exception.type"] == "AttributeError" for span in error_spans
    )
    server_error = next(span for span in error_spans if span.name == "GET unmatched")
    stage_error = next(span for span in error_spans if span.name == "classification")
    assert server_error.attributes["error.type"] == "500"
    assert stage_error.attributes["error.type"] == "AttributeError"
    assert all(
        re.fullmatch(
            r"vocabulary\.py:[1-9][0-9]{0,5}", span.attributes["exception.location"]
        )
        for span in error_spans
    )
    assert all("canary" not in span.to_json() for span in error_spans)
    assert all("NoneType" not in span.to_json() for span in error_spans)
    assert all("/home/" not in span.to_json() for span in error_spans)
    assert "NoneType" not in caplog.text
    provider.shutdown()


def test_http_error_type_is_bounded_and_omitted_for_server_client_errors(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(observability.trace, "get_tracer", provider.get_tracer)
    client = TestClient(_app(), raise_server_exceptions=False)

    assert client.get("/missing").status_code == 404
    assert client.get("/handled-error").status_code == 503

    spans = exporter.get_finished_spans()
    client_error = next(
        span for span in spans if span.attributes["http.response.status_code"] == 404
    )
    server_error = next(
        span for span in spans if span.attributes["http.response.status_code"] == 503
    )
    assert "error.type" not in client_error.attributes
    assert server_error.attributes["error.type"] == "503"
    assert "exception.type" not in server_error.attributes
    assert "private-canary-detail" not in " ".join(span.to_json() for span in spans)
    provider.shutdown()


def test_exception_type_allowlist_collapses_custom_types():
    class PatientNameCanary(Exception):
        pass

    assert observability._safe_exception_type(PatientNameCanary) == "UnexpectedError"


def test_invalid_internal_status_is_normalized_to_five_xx():
    for status, expected in (
        (100, "1xx"),
        (199, "1xx"),
        (200, "2xx"),
        (301, "3xx"),
        (404, "4xx"),
        (500, "5xx"),
        (599, "5xx"),
    ):
        assert observability._status_class(status) == expected

    for invalid_status in (None, True, 0, 99, 600, -1):
        assert observability._safe_http_status(invalid_status) == 500
        assert observability._status_class(invalid_status) == "5xx"

    client = TestClient(_app(), raise_server_exceptions=False)
    five_xx = observability._REQUESTS.labels(
        method="GET", route="unmatched", status="5xx"
    )
    before = five_xx._value.get()
    response = client.get("/invalid-status")

    assert response.status_code == 600
    assert five_xx._value.get() == before + 1
    assert not any(
        sample.labels.get("status") == "6xx"
        for metric in observability._REQUESTS.collect()
        for sample in metric.samples
        if sample.name == "prediction_http_requests_total"
    )


def test_metrics_do_not_depend_on_tracing_and_probes_are_excluded(monkeypatch, caplog):
    provider = trace.NoOpTracerProvider()
    monkeypatch.setattr(observability.trace, "get_tracer", provider.get_tracer)
    client = TestClient(_app())
    requests = observability._REQUESTS.labels(
        method="POST", route="/predict", status="2xx"
    )
    stage = observability._STAGE_DURATION.labels(stage="parsing")
    request_count = requests._value.get()
    stage_count = next(
        s.value for s in stage.collect()[0].samples if s.name.endswith("_count")
    )
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    assert (
        client.post(
            "/predict",
            content="private-canary",
            headers={
                "traceparent": "00-11111111111111111111111111111111-2222222222222222-01"
            },
        ).status_code
        == 200
    )
    assert "trace_id=" not in caplog.text
    assert requests._value.get() == request_count + 1
    assert (
        next(s.value for s in stage.collect()[0].samples if s.name.endswith("_count"))
        == stage_count + 1
    )
    before_probe = sum(
        s.value
        for m in observability._REQUESTS.collect()
        for s in m.samples
        if s.name.endswith("_total")
    )
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200
    assert (
        sum(
            s.value
            for m in observability._REQUESTS.collect()
            for s in m.samples
            if s.name.endswith("_total")
        )
        == before_probe
    )


def test_request_logs_distinguish_server_errors_from_expected_client_errors(caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    client = TestClient(_app(), raise_server_exceptions=False)

    assert client.get("/missing").status_code == 404
    assert client.get("/error").status_code == 500

    request_records = [
        record
        for record in caplog.records
        if "request completed" in record.getMessage()
    ]
    client_error = next(
        record for record in request_records if "status=404" in record.getMessage()
    )
    server_error = next(
        record for record in request_records if "status=500" in record.getMessage()
    )
    assert client_error.levelno == logging.INFO
    assert server_error.levelno == logging.ERROR
    assert "error=true" in server_error.getMessage()
    assert "private-canary-exception" not in caplog.text


def test_handled_server_errors_keep_a_neutral_safe_category(caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    client = TestClient(_app(), raise_server_exceptions=False)

    assert client.get("/handled-error").status_code == 503

    request_record = next(
        record for record in caplog.records if "status=503" in record.getMessage()
    )
    assert request_record.levelno == logging.ERROR
    assert "error_category=handled_server_error" in request_record.getMessage()
    assert "private-canary-detail" not in caplog.text

    assert client.get("/returned-server-error").status_code == 503
    returned_response_record = [
        record for record in caplog.records if "status=503" in record.getMessage()
    ][-1]
    assert (
        "error_category=handled_server_error" in returned_response_record.getMessage()
    )


def test_failed_readiness_is_counted_and_logged_without_exception_details(caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    failures = observability._READINESS_FAILURES
    before = failures._value.get()
    client = TestClient(_app(readiness_failure=True), raise_server_exceptions=False)

    response = client.get("/ready")

    assert response.status_code == 503
    assert failures._value.get() == before + 1
    record = next(
        record
        for record in caplog.records
        if "readiness check failed" in record.getMessage()
    )
    assert record.levelno == logging.ERROR
    assert "route=/ready" in record.getMessage()
    assert "status=503" in record.getMessage()
    assert "error_category=prediction_models_not_ready" in record.getMessage()
    assert "private-canary-detail" not in caplog.text


def test_readiness_handler_exception_keeps_only_safe_type_and_location(caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    client = TestClient(
        _app(readiness_handler_error=True), raise_server_exceptions=False
    )

    response = client.get("/ready?private=canary")

    assert response.status_code == 500
    record = next(
        record
        for record in caplog.records
        if "readiness check failed" in record.getMessage()
    )
    assert record.levelno == logging.ERROR
    assert record.getMessage().startswith(
        "readiness check failed route=/ready status=500 "
        "error_category=readiness_handler_failed error_type=AttributeError "
    )
    assert re.search(
        r"error_location=vocabulary\.py:[1-9][0-9]{0,5}$", record.getMessage()
    )
    assert "canary" not in caplog.text
    assert "NoneType" not in caplog.text


def test_rejected_readiness_request_is_info_and_omits_response_details(caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    client = TestClient(_app(readiness_status=404), raise_server_exceptions=False)

    response = client.get("/ready?private=canary")

    assert response.status_code == 404
    record = next(
        record
        for record in caplog.records
        if "readiness check failed" in record.getMessage()
    )
    assert record.levelno == logging.INFO
    assert record.getMessage() == (
        "readiness check failed route=/ready status=404 error_category=client_rejected"
    )
    assert "canary" not in caplog.text


def test_stage_failure_counter_exposes_zero_series_for_each_known_stage():
    samples = {
        sample.labels["stage"]: sample.value
        for metric in observability._STAGE_FAILURES.collect()
        for sample in metric.samples
        if sample.name == "prediction_stage_failures_total"
    }

    assert set(samples) == observability._STAGES
    assert samples["enrichment"] == 0


def test_telemetry_readiness_gauge_is_exposed_without_request_traffic():
    samples = [
        sample
        for metric in observability._TELEMETRY_READY.collect()
        for sample in metric.samples
        if sample.name == "prediction_telemetry_ready"
    ]

    assert len(samples) == 1
    assert samples[0].labels == {}
    assert samples[0].value == 1


def test_request_and_duration_metrics_expose_bounded_idle_series():
    request_samples = {
        (
            sample.labels["method"],
            sample.labels["route"],
            sample.labels["status"],
        ): sample.value
        for metric in observability._REQUESTS.collect()
        for sample in metric.samples
        if sample.name == "prediction_http_requests_total"
    }
    expected_requests = {
        (method, route, status)
        for method in observability._METHODS
        for route in observability._METRIC_ROUTES
        for status in observability._STATUS_CLASSES
    }
    assert expected_requests <= request_samples.keys()
    assert request_samples[("OTHER", "/predict/followup", "1xx")] == 0

    request_duration_counts = {
        (sample.labels["method"], sample.labels["route"]): sample.value
        for metric in observability._REQUEST_DURATION.collect()
        for sample in metric.samples
        if sample.name == "prediction_http_request_duration_seconds_count"
    }
    expected_request_durations = {
        (method, route)
        for method in observability._METHODS
        for route in observability._METRIC_ROUTES
    }
    assert expected_request_durations <= request_duration_counts.keys()
    assert request_duration_counts[("OTHER", "/predict/followup")] == 0

    stage_duration_counts = {
        sample.labels["stage"]: sample.value
        for metric in observability._STAGE_DURATION.collect()
        for sample in metric.samples
        if sample.name == "prediction_stage_duration_seconds_count"
    }
    assert set(stage_duration_counts) == observability._STAGES


def test_stage_failure_counter_increments_without_tracing_and_has_only_stage_label(
    monkeypatch,
):
    provider = trace.NoOpTracerProvider()
    monkeypatch.setattr(observability.trace, "get_tracer", provider.get_tracer)
    failures = observability._STAGE_FAILURES.labels(stage="classification")
    before = failures._value.get()
    client = TestClient(_app(), raise_server_exceptions=False)

    response = client.get("/error?private=canary")

    assert response.status_code == 500
    assert failures._value.get() == before + 1
    samples = [
        sample
        for metric in observability._STAGE_FAILURES.collect()
        for sample in metric.samples
        if sample.name == "prediction_stage_failures_total"
        and sample.labels == {"stage": "classification"}
    ]
    assert len(samples) == 1
    assert samples[0].value == before + 1


def test_non_recording_remote_parent_does_not_create_an_exemplar():
    context = trace.SpanContext(
        trace_id=int("11" * 16, 16),
        span_id=int("22" * 8, 16),
        is_remote=True,
        trace_flags=trace.TraceFlags(1),
    )
    with trace.use_span(trace.NonRecordingSpan(context)):
        assert observability._exemplar() is None


def test_real_app_does_not_enable_framework_instrumentation(monkeypatch):
    from prediction_service.api import app

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: provider)
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    client = TestClient(app, raise_server_exceptions=False)

    assert client.get("/health?private=private-canary").status_code == 200
    assert not exporter.get_finished_spans()
    assert client.get("/private-canary?private=private-canary").status_code == 404
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "GET unmatched"
    assert "private-canary" not in spans[0].to_json()
    provider.shutdown()


def test_slow_exporter_does_not_block_requests_and_recovers(monkeypatch):
    class PausedExporter(SpanExporter):
        def __init__(self):
            self.started = Event()
            self.release = Event()
            self.spans = []

        def export(self, spans):
            self.started.set()
            if not self.release.wait(timeout=10):
                return SpanExportResult.FAILURE
            self.spans.extend(spans)
            return SpanExportResult.SUCCESS

        def shutdown(self):
            pass

    exporter = PausedExporter()
    monkeypatch.setenv("TRACING_ENABLED", "true")
    monkeypatch.setenv("TRACING_SAMPLE_RATE", "1")
    monkeypatch.setenv("METRICS_PORT", "0")
    monkeypatch.setattr(observability, "OTLPSpanExporter", lambda **_: exporter)
    monkeypatch.setattr(trace, "set_tracer_provider", lambda _: None)
    provider, server = observability.start_observability()
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    client = TestClient(_app())
    try:
        assert client.post("/predict").status_code == 200
        with ThreadPoolExecutor(max_workers=2) as pool:
            flush = pool.submit(provider.force_flush, 10000)
            assert exporter.started.wait(timeout=3)
            request = pool.submit(client.post, "/predict")
            try:
                assert request.result(timeout=2).status_code == 200
            finally:
                exporter.release.set()
            assert flush.result(timeout=5)
        assert provider.force_flush(timeout_millis=5000)
        assert len(exporter.spans) >= 4
    finally:
        exporter.release.set()
        observability.stop_observability(provider, server)
