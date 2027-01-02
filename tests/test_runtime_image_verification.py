"""Exercise the Python checks embedded in the runtime release workflow."""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WORKFLOW = (
    Path(__file__).resolve().parents[1] / ".github/workflows/publish-model-runtime.yml"
).read_text()


def run_check(filename, data, *args, architectures=("amd64",)):
    pattern = r"python3 -[^\n]*<<'PY'\n(?P<body>.*?)\n          PY"
    bodies = re.findall(pattern, WORKFLOW, re.DOTALL)
    code = next(body for body in bodies if f"/tmp/{filename}" in body)
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory) / filename
        fixture.write_text(json.dumps(data))
        code = "\n".join(line.removeprefix("          ") for line in code.splitlines())
        code = code.replace(f"/tmp/{filename}", str(fixture))
        env = {**os.environ, "ARCHITECTURES": json.dumps(architectures)}
        return subprocess.run(
            [sys.executable, "-", *args],
            input=code,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )


class RuntimeImageVerificationTests(unittest.TestCase):
    def test_digest_artifacts_are_read_for_one_or_two_platforms(self):
        self.assertIn(
            "pattern: runtime-*\n          path: digests\n          merge-multiple: true",
            WORKFLOW,
        )
        start = WORKFLOW.index(
            "          image=ghcr.io/disease-prediction-aset26/disease-prediction-ai-runtime\n",
            WORKFLOW.index("name: Publish the tested image index"),
        )
        end = WORKFLOW.index('          [[ "$IMAGE_VERSION"', start)
        script = "\n".join(
            line.removeprefix("          ") for line in WORKFLOW[start:end].splitlines()
        )
        script += '\nprintf "%s\\n" "${refs[@]}"\n'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "digests"
            path.mkdir()
            image = "ghcr.io/disease-prediction-aset26/disease-prediction-ai-runtime@sha256:"
            (path / "image-ref-amd64.txt").write_text(image + "a" * 64)
            (path / "image-ref-arm64.txt").write_text(image + "b" * 64)
            for architectures in (("amd64",), ("amd64", "arm64")):
                with self.subTest(architectures=architectures):
                    result = subprocess.run(
                        ["bash", "-euo", "pipefail", "-c", script],
                        cwd=directory,
                        env={**os.environ, "ARCHITECTURES": json.dumps(architectures)},
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(
                        len(result.stdout.splitlines()), len(architectures)
                    )

    def test_base_platforms_follow_selection(self):
        manifest = {
            "manifests": [{"platform": {"os": "linux", "architecture": "amd64"}}]
        }
        self.assertEqual(run_check("base-manifest.json", manifest).returncode, 0)
        self.assertNotEqual(
            run_check(
                "base-manifest.json", manifest, architectures=("amd64", "arm64")
            ).returncode,
            0,
        )

    def test_base_labels_accept_single_platform_and_reject_wrong_revision(self):
        config = {
            "os": "linux",
            "architecture": "amd64",
            "config": {
                "Labels": {
                    "org.opencontainers.image.revision": "correct",
                    "org.opencontainers.image.source": "https://github.com/org/repo",
                }
            },
        }
        self.assertEqual(
            run_check("base-configs.json", config, "correct", "org/repo").returncode, 0
        )
        self.assertNotEqual(
            run_check("base-configs.json", config, "incorrect", "org/repo").returncode,
            0,
        )

    def test_runtime_index_requires_the_exact_scanned_digest(self):
        digest = "sha256:" + "a" * 64
        manifest = {
            "manifests": [
                {"platform": {"os": "linux", "architecture": "amd64"}, "digest": digest}
            ]
        }
        self.assertEqual(
            run_check("runtime-manifest.json", manifest, "image@" + digest).returncode,
            0,
        )
        self.assertNotEqual(
            run_check(
                "runtime-manifest.json", manifest, "image@sha256:" + "b" * 64
            ).returncode,
            0,
        )
        self.assertNotEqual(
            run_check(
                "runtime-manifest.json",
                manifest,
                "image@" + digest,
                "image@" + digest,
                architectures=("amd64", "arm64"),
            ).returncode,
            0,
        )

    def test_runtime_labels_accept_flat_single_platform_and_multi_platform(self):
        labels = {
            "org.opencontainers.image.version": "1.0.0",
            "org.opencontainers.image.revision": "revision",
        }
        single = {"os": "linux", "architecture": "amd64", "config": {"Labels": labels}}
        multi = {"linux/amd64": single, "linux/arm64": {"config": {"Labels": labels}}}
        self.assertEqual(
            run_check("runtime-configs.json", single, "1.0.0", "revision").returncode, 0
        )
        self.assertEqual(
            run_check(
                "runtime-configs.json",
                multi,
                "1.0.0",
                "revision",
                architectures=("amd64", "arm64"),
            ).returncode,
            0,
        )
        self.assertNotEqual(
            run_check("runtime-configs.json", single, "1.0.0", "bad").returncode, 0
        )
