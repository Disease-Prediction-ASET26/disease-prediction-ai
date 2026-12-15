from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from fastapi import FastAPI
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


def _app():
    app = FastAPI()
    app.add_middleware(observability.ObservabilityMiddleware)

    @app.post("/predict")
    def predict():
        with observability.stage("parsing"):
            return {"result": "ok"}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/error")
    def error():
        with observability.stage("classification"):
            raise RuntimeError("private-canary-exception")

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
    assert all("canary" not in str(span.to_json()) for span in spans)
    assert "canary" not in caplog.text
    assert "trace_id=11111111111111111111111111111111" in caplog.text

    exporter.clear()
    assert client.get("/error?private=canary", headers=headers).status_code == 500
    assert all("canary" not in span.to_json() for span in exporter.get_finished_spans())
    assert "private-canary-exception" not in caplog.text
    provider.shutdown()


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
    assert (
        sum(
            s.value
            for m in observability._REQUESTS.collect()
            for s in m.samples
            if s.name.endswith("_total")
        )
        == before_probe
    )


def test_stage_failure_counter_exposes_zero_series_for_each_known_stage():
    samples = {
        sample.labels["stage"]: sample.value
        for metric in observability._STAGE_FAILURES.collect()
        for sample in metric.samples
        if sample.name == "prediction_stage_failures_total"
    }

    assert set(samples) == observability._STAGES
    assert samples["enrichment"] == 0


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
