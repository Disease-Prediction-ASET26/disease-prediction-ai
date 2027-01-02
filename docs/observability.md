# Prediction service telemetry

Run commands from this repository root unless a step gives another directory.

## Request and stage telemetry

The service records request counts and duration histograms, plus separate parsing, extraction,
negation, linking, classification, and enrichment durations and a stage failure counter. The counter
exposes a zero-valued series for each fixed stage, even before its first failure. Request counters
and request duration histograms are initialized for each fixed route, method, and status
combination. Stage duration histograms are initialized for each stage. `prediction_telemetry_ready`
stays at `1` when this bounded metric set is initialized, even before traffic arrives. The
production alert uses it to detect a scraped AI endpoint that is missing the application's
telemetry. These metrics are available at zero before traffic arrives. Only HTTP status classes from
1xx through 5xx are emitted; invalid internal status values are recorded as 500/5xx. Failure counts
and other metrics do not depend on tracing. Successful health and readiness probes stay quiet;
failed readiness checks increment the label-free `prediction_readiness_failures_total` counter and
log a fixed category with an allowlisted exception type and app-relative source location when
available. Logs never include exception messages or stack traces. Metrics and traces contain fixed
route and stage names, not request bodies, query values, symptoms, or exception messages. FastAPI's
native telemetry is disabled to avoid duplicate spans and raw URL fields; the service's own
middleware emits the bounded telemetry instead.

Set `METRICS_PORT` to a nonzero port to start a separate Prometheus listener. It binds to all pod
interfaces, so restrict it to monitoring with a network policy. The default `0` disables the
listener. The current deployment uses one worker per pod; the metrics listener does not aggregate
multiple workers.

Set `TRACING_ENABLED=true` to send sampled OpenTelemetry traces by HTTP. Set `TRACING_ENDPOINT` to
the private collector's complete `/v1/traces` URL and `TRACING_SAMPLE_RATE` to a value from `0` to
`1` (default `0.1`). A sampled parent is followed. The exporter uses a bounded queue and short
timeouts; delivery can be lost when the collector is unavailable. The service disables Uvicorn
access and ASGI trace logs and logs the fixed method, route, and response status for each non-probe
request. Completed 1xx–4xx responses use INFO; 5xx responses and unhandled failures use ERROR and
mark the request as an error. Trace resources use `service.name=ai` to match application logs and
metrics. `DEPLOYMENT_ENVIRONMENT` is recorded only for `development`, `production`, or `local`;
unset values default to `local`, and other values become `unknown`. Completion logs include a
non-negative integer `duration_ms` capped at 999,999,999, including when a trace is not sampled.
Sampled requests also include trace and span IDs. WebSocket support is disabled in the documented
and container commands; the API does not provide WebSocket routes. HTTP server spans set
`error.type` to the bounded status code for 5xx responses; 4xx responses do not set it.
Prediction-stage error spans set `error.type` to the allowlisted exception type. When an exception
is available, spans also include the allowlisted `exception.type` and app-relative source location;
successful spans do not include these fields. Spans never include exception messages or stack
traces. Handled 5xx responses include a fixed error category in the request log and error span,
without recording a response detail or exception message. A missing model uses
`model_not_configured` on API requests and `prediction_models_not_ready` on `/ready`; both include
only the allowlisted exception type and app-relative source location. The response never includes
the server's model path. For unexpected server exceptions and failed readiness checks, the request
log includes an allowlisted exception type and an application source location when available. The
logs omit exception messages, chained causes, and tracebacks. Startup and shutdown failures are
logged without exception details. This protection starts when the observability module loads; it
does not sanitize messages from other application or third-party loggers. A request still returns
500 when the response has not started. If a streamed response has already started, the connection
closes and the request log marks the error. Do not send untrusted traffic directly to the private
service or put sensitive information in new log messages.
