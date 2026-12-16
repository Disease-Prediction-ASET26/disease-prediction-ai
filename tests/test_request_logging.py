from __future__ import annotations

import base64
import os
import re
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest

_PARENT = "00-11111111111111111111111111111111-2222222222222222-01"
_UNSAMPLED_PARENT = "00-33333333333333333333333333333333-4444444444444444-00"


def _port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _env(tmp_path, **values):
    root = Path(__file__).resolve().parents[1]
    python_path = os.pathsep.join(
        (str(tmp_path), str(root), os.environ.get("PYTHONPATH", ""))
    )
    return dict(os.environ, PYTHONPATH=python_path, **values)


def _wait_for_server(process, base):
    deadline = time.monotonic() + 15
    while True:
        if process.poll() is not None:
            pytest.fail("Uvicorn exited before becoming ready")
        try:
            with urlopen(
                f"{base}/health?probe=private-query-canary", timeout=1
            ) as response:
                assert response.status == 200
            return
        except URLError:
            if time.monotonic() >= deadline:
                pytest.fail("Uvicorn did not become ready")
            time.sleep(0.1)


@pytest.mark.parametrize(
    ("sampled", "launch"), [(False, "normal"), (True, "trace"), (False, "programmatic")]
)
def test_uvicorn_request_and_exception_logs(tmp_path, sampled, launch):
    app_file = tmp_path / "logging_test_app.py"
    app_file.write_text(
        """\
import os
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from prediction_service.observability import ObservabilityMiddleware
from prediction_service.vocabulary import normalise_symptom

if os.environ['TEST_SAMPLED'] == 'true':
    trace.set_tracer_provider(TracerProvider())
app = FastAPI()
app.add_middleware(ObservabilityMiddleware)

@app.get('/health')
@app.get('/ready')
def health(fail: bool = False):
    if fail:
        raise RuntimeError('private-probe-canary') from ValueError('private-probe-cause-canary')
    return {'status': 'ok'}

@app.get('/diseases/{name}')
def disease(name: str):
    return {'status': 'ok'}

@app.post('/predict')
def predict():
    return {'status': 'ok'}

@app.get('/unavailable')
def unavailable():
    raise HTTPException(status_code=503, detail='service unavailable')

@app.get('/unhandled')
def unhandled():
    raise RuntimeError('private-error-canary') from ValueError('private-cause-canary')

@app.get('/source')
def source():
    return normalise_symptom(None)

@app.get('/stream')
def stream():
    async def chunks():
        yield b'private-stream-body-canary'
        raise RuntimeError('private-stream-error-canary') from ValueError('private-stream-cause-canary')
    return StreamingResponse(chunks())

@app.get('/background')
def background(tasks: BackgroundTasks):
    def fail():
        raise RuntimeError('private-background-canary') from ValueError('private-background-cause-canary')
    tasks.add_task(fail)
    return {'status': 'complete'}
""",
        encoding="utf-8",
    )
    port = _port()
    env = _env(tmp_path, TEST_SAMPLED=str(sampled).lower())
    if launch == "programmatic":
        # Import the application before Uvicorn configures logging.
        command = [
            sys.executable,
            "-c",
            (
                "from logging_test_app import app; import uvicorn; "
                f"uvicorn.run(app, host='127.0.0.1', port={port}, "
                "log_level='trace', access_log=True, lifespan='off', ws='none')"
            ),
        ]
    else:
        command = [
            sys.executable,
            "-m",
            "uvicorn",
            "logging_test_app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ws",
            "none",
        ]
        if launch == "trace":
            command += ["--access-log", "--log-level", "trace", "--lifespan", "off"]
        else:
            command += ["--no-access-log"]
    log_file = (tmp_path / "uvicorn.log").open("w+", encoding="utf-8")
    process = subprocess.Popen(
        command, env=env, stdout=log_file, stderr=subprocess.STDOUT, text=True
    )
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_for_server(process, base)
        headers = {"traceparent": _PARENT}
        request = Request(
            f"{base}/diseases/private-path-canary?query=private-query-canary",
            headers=headers,
        )
        with urlopen(request, timeout=5) as response:
            assert response.status == 200
        if sampled:
            request = Request(
                f"{base}/predict?query=private-query-canary",
                data=b"private-body-canary",
                headers={"traceparent": _UNSAMPLED_PARENT},
                method="POST",
            )
            with urlopen(request, timeout=5) as response:
                assert response.status == 200
        request = Request(
            f"{base}/predict?query=private-query-canary",
            data=b"private-body-canary",
            headers=headers,
            method="POST",
        )
        with urlopen(request, timeout=5) as response:
            assert response.status == 200
        with pytest.raises(HTTPError) as error:
            urlopen(
                Request(
                    f"{base}/unknown-private-path?query=private-query-canary",
                    headers=headers,
                ),
                timeout=5,
            )
        assert error.value.code == 404
        with pytest.raises(HTTPError) as error:
            urlopen(Request(f"{base}/unavailable", headers=headers), timeout=5)
        assert error.value.code == 503
        assert b"service unavailable" in error.value.read()

        def unexpected():
            try:
                urlopen(
                    Request(
                        f"{base}/unhandled?query=private-query-canary", headers=headers
                    ),
                    timeout=5,
                )
            except HTTPError as error:
                assert error.code == 500
                assert b"private-error-canary" not in error.read()
            else:
                pytest.fail("Expected an HTTP 500 response")

        unexpected()
        with pytest.raises(HTTPError) as error:
            urlopen(f"{base}/source", timeout=5)
        assert error.value.code == 500
        for endpoint in ("health", "ready"):
            with urlopen(f"{base}/{endpoint}", timeout=5) as response:
                assert response.status == 200
        for endpoint in ("health", "ready"):
            with pytest.raises(HTTPError) as error:
                urlopen(
                    f"{base}/{endpoint}?fail=true&query=private-query-canary", timeout=5
                )
            assert error.value.code == 500
            assert b"private-probe-canary" not in error.value.read()

        request = Request(f"{base}/stream?query=private-query-canary", headers=headers)
        with urlopen(request, timeout=5) as response:
            assert response.status == 200
            with pytest.raises((IncompleteRead, ConnectionResetError)):
                response.read()
        with urlopen(
            Request(f"{base}/background", headers=headers), timeout=5
        ) as response:
            assert response.status == 200
            assert b'"status":"complete"' in response.read()

        def successful():
            with urlopen(
                Request(f"{base}/diseases/private-path-canary", headers=headers),
                timeout=5,
            ) as response:
                assert response.status == 200

        cases = [
            ("unhandled", "RuntimeError", f"{4096 + i:032x}") for i in range(3)
        ] + [("source", "AttributeError", f"{8192 + i:032x}") for i in range(3)]

        def concurrent_failure(endpoint, trace_id):
            traceparent = f"00-{trace_id}-2222222222222222-01"
            with pytest.raises(HTTPError) as error:
                urlopen(
                    Request(f"{base}/{endpoint}", headers={"traceparent": traceparent}),
                    timeout=5,
                )
            assert error.value.code == 500

        with ThreadPoolExecutor(max_workers=9) as pool:
            futures = [
                pool.submit(concurrent_failure, endpoint, trace_id)
                for endpoint, _, trace_id in cases
            ] + [pool.submit(successful) for _ in range(3)]
            for future in futures:
                future.result()

        # A WebSocket upgrade is rejected as an upgrade and still contains no raw URL
        # in logs, even if a WebSocket protocol package is installed.
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(
                b"GET /diseases/private-ws-path-canary?query=private-ws-query-canary HTTP/1.1\r\n"
                b"Host: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                b"Authorization: Bearer private-ws-authorization-canary\r\n"
                b"Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: "
                + base64.b64encode(b"websocket-nonce!")
                + b"\r\n\r\n"
            )
            assert b" 101 " not in sock.recv(4096).split(b"\r\n", 1)[0]
        time.sleep(0.2)
    finally:
        process.terminate()
        process.wait(timeout=10)
        log_file.seek(0)
        output = log_file.read()
        log_file.close()

    assert "request completed method=GET route=/diseases/{name} status=200" in output
    assert "request completed method=POST route=/predict status=200" in output
    assert "request completed method=GET route=unmatched status=404" in output
    assert (
        "request completed method=GET route=unmatched status=503 error=true" in output
    )
    assert any(
        line.startswith("ERROR:")
        and "request completed method=GET route=unmatched status=503 error=true" in line
        for line in output.splitlines()
    )
    assert (
        "request completed method=GET route=unmatched status=500 error=true" in output
    )
    assert (
        "request completed method=GET route=unmatched status=200 error=true" in output
    )
    completion_lines = [
        line for line in output.splitlines() if "request completed" in line
    ]
    assert completion_lines
    assert all(
        re.search(r"\bduration_ms=[0-9]{1,9}(?:\s|$)", line)
        for line in completion_lines
    )
    # One each for the unhandled and source requests, both probes, stream,
    # background task, and six simultaneous failed requests.
    assert output.count("ASGI operation failed type=") == 12
    assert "ASGI operation failed type=AttributeError location=vocabulary.py:" in output
    assert "private-" not in output
    assert "unknown-private-path" not in output
    assert "Traceback" not in output
    assert "route=/health" not in output
    assert (
        output.count(
            "readiness check failed route=/ready status=500 "
            "error_category=readiness_handler_failed"
        )
        == 1
    )
    if sampled:
        assert "trace_id=11111111111111111111111111111111 span_id=" in output
        predict_logs = [
            line
            for line in completion_lines
            if "method=POST route=/predict status=200" in line
        ]
        assert len(predict_logs) == 2
        assert sum("trace_id=" in line for line in predict_logs) == 1
        assert sum("trace_id=" not in line for line in predict_logs) == 1
        for endpoint, error_type, trace_id in cases:
            lines = [
                line for line in output.splitlines() if f"trace_id={trace_id} " in line
            ]
            assert len(lines) == 1
            assert f"error_type={error_type}" in lines[0]
            expected_location = "vocabulary.py:" if endpoint == "source" else "external"
            assert f"error_location={expected_location}" in lines[0]
    else:
        assert "trace_id=" not in output


@pytest.mark.parametrize("stage", ["startup", "shutdown"])
def test_uvicorn_lifespan_failures_do_not_log_exception_text(tmp_path, stage):
    (tmp_path / "lifespan_test_app.py").write_text(
        """\
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from prediction_service.observability import ObservabilityMiddleware

@asynccontextmanager
async def lifespan(app):
    if os.environ['FAIL_STAGE'] == 'startup':
        raise RuntimeError('private-startup-canary') from ValueError('private-startup-cause-canary')
    yield
    if os.environ['FAIL_STAGE'] == 'shutdown':
        raise RuntimeError('private-shutdown-canary') from ValueError('private-shutdown-cause-canary')

app = FastAPI(lifespan=lifespan)
app.add_middleware(ObservabilityMiddleware)

@app.get('/health')
def health():
    return {'status': 'ok'}
""",
        encoding="utf-8",
    )
    port = _port()
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "lifespan_test_app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ws",
            "none",
            "--access-log",
            "--log-level",
            "trace",
        ],
        env=_env(tmp_path, FAIL_STAGE=stage),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        if stage == "shutdown":
            _wait_for_server(process, f"http://127.0.0.1:{port}")
            process.terminate()
        output, _ = process.communicate(timeout=15)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()

    if stage == "startup":
        assert process.returncode != 0
    assert "ASGI lifecycle failed" in output
    assert f"Application {stage} failed" in output
    assert "private-" not in output
    assert "Traceback" not in output
