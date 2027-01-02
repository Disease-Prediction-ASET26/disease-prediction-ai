# Build and check prediction images

Run commands from this repository root unless a step gives another directory.

## Docker images

Run the commands below from the AI repository unless a step names another repository. Builds need
Docker and network access to download dependencies. The model downloads and images need several
gigabytes of disk space.

| File                       | Purpose                                                                               | Model files                                                    |
| -------------------------- | ------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| `Dockerfile.local`         | Development server, training, and Python tests. Uses Uvicorn reload.                  | Mount the classifier. Parser models can download on first use. |
| `Dockerfile.dev`           | Non-root dev API image with debug logging.                                            | Supply the classifier and parser models separately.            |
| `Dockerfile.prod`          | Non-root production base API image with info logging.                                 | Supply the classifier and parser models separately.            |
| `Dockerfile.model-runtime` | Add a reviewed classifier and pinned parser models to a dev or production base image. | Included in the resulting image.                               |

All images expose port `8000`. The dev and production base images run in Hugging Face offline mode
and expect parser files at `/app/models/clinical-ner` and `/app/models/minilm`. A base image alone
does not contain those files or the classifier. The model runtime includes them and starts offline.

## Prepare models for the application stack

The
[Docker guides](https://github.com/Disease-Prediction-ASET26/disease-prediction-docker/tree/main/docs)
own the shared Compose profiles and commands. Before starting a profile, put `best.joblib` and its
`best.manifest.json` under this repository's `models/` directory. See [training](training.md) to
create a classifier.

The dev and production profiles also need the pinned parser assets. With the Python environment
active, run from this repository root:

```bash
python -m pip install huggingface-hub==1.6.0
python download-model-assets.py models
```

The script reads `model-assets.json` and creates `models/clinical-ner` and `models/minilm`. The
local profile can download models on first use and keeps the cache in a Docker volume. Shared
Compose profiles mount the model files; they do not build `Dockerfile.model-runtime`.

### Build and check a base image

From the AI repository, build the image you need:

```bash
docker build -f Dockerfile.local -t disease-prediction-ai:local .
docker build -f Dockerfile.dev -t disease-prediction-ai:dev .
docker build -f Dockerfile.prod -t disease-prediction-ai:prod .
```

The local image includes test dependencies. To run the tests in it:

```bash
docker run --rm disease-prediction-ai:local python -m pytest tests
```

For the dev image, prepare `models/best.joblib`, `models/best.manifest.json`, `models/clinical-ner`,
and `models/minilm` as described above. Then run:

```bash
docker run --rm --name ai-check \
  -v "$PWD/models:/app/models:ro" \
  -p 127.0.0.1:18000:8000 disease-prediction-ai:dev
```

In another terminal, check `curl --fail http://localhost:18000/ready`. Model loading can take time.
`/health` only checks the process; `/ready` loads the classifier and parser and reports whether
predictions can run. Send the sample request in [HTTP API](api.md) to port `18000`. Stop with
Ctrl+C. To check `Dockerfile.prod`, use its image and a free host port instead.

### How the model runtime is built

CI caches only the public, pinned model-assets build stage in the GitHub Actions cache. It does not
cache the reviewed classifier or the resulting private runtime image. The job log reports build,
scan, offline test, and push times. Cache export is optional; a cache miss builds the assets again.

`Dockerfile.model-runtime` takes an existing API base image through the required `AI_BASE_IMAGE`
build argument. Its asset stage downloads the exact ClinicalBERT and MiniLM files and revisions
listed in `model-assets.json`. The final stage copies those files, the current Python service,
`best.joblib`, `best.manifest.json`, and the committed root `associations.json` and
`disease_knowledge.json` into the base image. It sets their runtime paths and Hugging Face offline
mode. Build arguments also record the model version, checksums, and source revisions in image
labels.

The Dockerfile does not train a classifier. The regular `.dockerignore` excludes `models/` and
joblib files. The Dockerfile therefore needs a separate build context with the reviewed classifier,
manifest, and associations table at its root. The publish script prepares this context (taking
`associations.json` from the repository root), verifies the artifact, builds and scans the image,
tests offline inference (including that the follow-up associations table loaded), and pushes the
result. See [Publish a trained model runtime](#publish-a-trained-model-runtime) for the release
command.

To build a local image without publishing, first build `disease-prediction-ai:dev` and prepare a
reviewed classifier and manifest in `models/`. The committed `associations.json` at the repository
root is used as-is. From the AI repository, run:

```bash
MODEL_CONTEXT=$(mktemp -d)
cp Dockerfile.model-runtime model-assets.json download-model-assets.py "$MODEL_CONTEXT/"
cp -R prediction_service "$MODEL_CONTEXT/"
cp models/best.joblib models/best.manifest.json "$MODEL_CONTEXT/"
cp associations.json disease_knowledge.json "$MODEL_CONTEXT/"
docker build -f "$MODEL_CONTEXT/Dockerfile.model-runtime" \
  --build-arg AI_BASE_IMAGE=disease-prediction-ai:dev \
  -t disease-prediction-ai:model-test "$MODEL_CONTEXT"
```

Start and check it without mounting model files:

```bash
docker run --rm --name ai-model-check \
  -p 127.0.0.1:18000:8000 disease-prediction-ai:model-test
```

Check `http://localhost:18000/ready` after startup. Stop with Ctrl+C and remove the temporary
context with `rm -r -- "$MODEL_CONTEXT"`. This local build is for testing; use the publish script
and release workflow for reviewed images. Only load joblib files from a trusted source: they can
execute code.

### Publish a trained model runtime

Use this command to put an already reviewed local classifier in GHCR as a candidate. Run it on a
native AMD64 or ARM64 host with Docker Buildx, Trivy, and package write access. Replace the base tag
and digest, architecture, and run metadata with values from a successful build of the same source
revision:

```sh
docker login ghcr.io
MODEL_VERSION='0.1.2-dev.gabcdef0.12345.1' \
scripts/publish-model-runtime.sh dev \
  'ghcr.io/disease-prediction-aset26/disease-prediction-ai-dev:0.1.2-dev.gabcdef0.12345.1@sha256:<base-digest>' \
  amd64 stage-12345-amd64 models
```

The base reference includes its SemVer tag and digest. `MODEL_VERSION` must match the checked-out
source revision and the base image tag. For a manual runtime build, the base image may come from an
earlier run for that same revision.

The script checks the artifact manifest, downloads pinned inference files, scans for fixable HIGH
and CRITICAL vulnerabilities, runs a prediction without network access, and publishes the tested
image. Record its printed digest for the GitHub release workflow. The workflow builds and checks
each enabled architecture and publishes its verified image index. GitOps stores the release tag and
resulting index digest together. Keep the source dataset in the ignored `data/` directory and never
include it in the runtime image.

---
