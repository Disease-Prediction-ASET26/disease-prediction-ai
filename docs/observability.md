# Prediction service metrics, traces, and logs

Use this guide to configure service telemetry and understand its fields. Metrics show request and
stage health. Logs show fixed operational diagnostics. Traces follow a sampled request from the
backend through parsing and prediction. Run commands from this repository root.

For dashboards, private collection paths, retention, and alerts, use the
[GitOps observability guides](https://github.com/Disease-Prediction-ASET26/disease-prediction-gitops/tree/main/docs/observability).
The
[project architecture](https://github.com/Disease-Prediction-ASET26/disease-prediction-docs/blob/main/project/architecture.md)
explains the backend and prediction boundary.

## Configure collection

| Variable                 | Default                           | Purpose                                                                 |
| ------------------------ | --------------------------------- | ----------------------------------------------------------------------- |
| `METRICS_PORT`           | `0`                               | Nonzero port for a separate Prometheus listener. `0` disables it.       |
| `TRACING_ENABLED`        | `false`                           | Export sampled OpenTelemetry traces when `true`.                        |
| `TRACING_ENDPOINT`       | `http://localhost:4318/v1/traces` | Full private collector URL, including `/v1/traces`.                     |
| `TRACING_SAMPLE_RATE`    | `0.1`                             | Sampling probability from `0` to `1`. A sampled parent is followed.     |
| `DEPLOYMENT_ENVIRONMENT` | `local`                           | `development`, `production`, or `local`. Other values become `unknown`. |

The metrics listener binds to all pod interfaces. Limit it to monitoring with a network policy. The
current deployment runs one worker per pod; this listener does not aggregate multiple workers. Keep
the API private. Deployment values and network rules are managed in
[GitOps](https://github.com/Disease-Prediction-ASET26/disease-prediction-gitops/tree/main/clusters).

The exporter uses a bounded queue and short timeouts. Collection failure can lose traces without
stopping prediction. Metrics do not depend on tracing or sampling.

## Read the metrics

| Metric                                     | Meaning                                                                      |
| ------------------------------------------ | ---------------------------------------------------------------------------- |
| `prediction_http_requests_total`           | Requests by fixed method, route, and HTTP status class.                      |
| `prediction_http_request_duration_seconds` | Request duration histogram by fixed method and route.                        |
| `prediction_stage_duration_seconds`        | Duration histogram for each fixed prediction stage.                          |
| `prediction_stage_failures_total`          | Failed stage count.                                                          |
| `prediction_telemetry_ready`               | `1` when the bounded metric set is initialized. This is not model readiness. |
| `prediction_readiness_failures_total`      | Failed model readiness checks, with no labels.                               |

The six stage names are `parsing`, `extraction`, `negation`, `linking`, `classification`, and
`enrichment`. Stage failure counters and all approved request, route, and status combinations are
initialized before traffic arrives. The production alert uses `prediction_telemetry_ready` to detect
missing instrumentation even when a scrape succeeds.

Only status classes 1xx through 5xx are emitted. Invalid internal statuses become 500/5xx. Metric
labels never contain request bodies, queries, symptoms, or exception messages. The definitions and
fixed field lists are in [the prediction service source](../prediction_service/).

## Follow a request in logs and traces

1. In Grafana, select the environment and prediction service in **Application Logs and Errors**.
2. Read the fixed method, route, status, and `duration_ms` in the request completion record.
3. Open its trace ID, when present, to inspect the backend request and prediction stages in Tempo.
4. If data is missing, check collection health and drop counters using the GitOps guide.

Each non-probe request gets a completion record. Completed 1xx–4xx responses use INFO. A 5xx or
unhandled failure uses ERROR. `duration_ms` is a non-negative integer, capped at 999,999,999, and is
present even when the trace is not sampled. Sampled requests also carry validated trace and span
IDs. Successful health and readiness probes stay quiet; failed readiness checks log a fixed
category.

The service uses `service.name=ai` to match logs and metrics. It disables Uvicorn access logging and
native ASGI tracing so those layers cannot add duplicate spans or raw URL fields. Documented and
container commands disable WebSocket support; the API has no WebSocket routes.

### Safe error fields

| Event                           | Retained fields                                                                                       |
| ------------------------------- | ----------------------------------------------------------------------------------------------------- |
| HTTP server 5xx span            | Bounded status code as `error.type`. A 4xx does not set it.                                           |
| Failed prediction stage         | Approved exception type as `error.type`.                                                              |
| Available exception             | Approved `exception.type` and application-relative `exception.location`. Successful spans omit these. |
| Handled 5xx                     | Fixed error category in the request log and span.                                                     |
| Missing model on an API request | `model_not_configured`.                                                                               |
| Missing model on `/ready`       | `prediction_models_not_ready`.                                                                        |

Logs and spans exclude exception messages, chained causes, tracebacks, and full stack traces. They
also exclude request and response content, query values, and symptoms. A missing-model response
never exposes the server's model path.

Unexpected server errors and failed readiness checks can keep an approved exception type and
application-relative location. Startup and shutdown failures omit exception details. If a response
has not started, an unexpected failure returns 500. If a streamed response has started, the
connection closes and the request record marks the failure.

These protections start when the observability module loads. They do not sanitize every application
or third-party logger. Keep sensitive content out of new messages and spans; do not rely on the
collector to remove it later.

## Check changes

Run the repository's [development checks](development.md) after changing instrumentation. For a
deployed end-to-end check, follow the GitOps observability guide with synthetic development data. Do
not create test assessments in production.
