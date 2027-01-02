# Disease Prediction service

The Python service maps symptom text to known symptoms and returns ranked conditions, explanations,
specialty suggestions, and follow-up questions. FastAPI exposes the HTTP API. The service also
checks deterministic red-flag rules. The backend owns user access and saved assessments.

## Before you start

- Use Python 3.11–3.13 or Docker.
- Prepare a trusted classifier and its manifest, or obtain the training dataset and follow
  [the training guide](docs/training.md).
- Local inference also needs the language models described in [setup](docs/development.md).
- For the complete app, use the
  [Docker repository](https://github.com/Disease-Prediction-ASET26/disease-prediction-docker).

## Quick start

1. Follow [installation](docs/development.md) to create a virtual environment and install the pinned
   dependencies and scispaCy model.
2. Put the reviewed classifier at `models/best.joblib`. For training and the artifact manifest,
   follow [the training guide](docs/training.md).
3. From this repository root, with the virtual environment active, run:

   ```bash
   uvicorn prediction_service.api:app --reload --no-access-log --ws none
   ```

Open `http://localhost:8000/docs` for the interactive API. `GET /health` checks the process.
`GET /ready` loads the classifier and parser assets before reporting readiness. Local runs can
download parser models on first use. Released runtime images contain pinned assets and start
offline.

## Common commands

Run from this repository root with the virtual environment active:

| Task                                      | Command                                                                     |
| ----------------------------------------- | --------------------------------------------------------------------------- |
| Run tests                                 | `python -m pytest tests`                                                    |
| Measure coverage                          | `python -m pytest tests --cov=prediction_service --cov-report=term-missing` |
| Run the parser demo                       | `python -m prediction_service.demo_parser`                                  |
| Train in the pinned container environment | `./scripts/train-model.sh`                                                  |
| Download pinned parser assets             | `python download-model-assets.py models`                                    |

The training script needs Docker, a clean source checkout, and the dataset at `data/dataset.csv`.
Keep datasets, model binaries, and local caches out of Git. Load only trusted joblib files; loading
them can execute code.

## Documentation

- [Prediction service guides](docs/): setup, pipeline, API, training, containers, and telemetry.
- [Service source](prediction_service/): parsing, prediction, follow-up, and HTTP behavior.
- [Release scripts](scripts/): training and runtime image publication.
- [Tests](tests/): model fakes, unit tests, API tests, and release-script checks.

## Related documentation

- [Project overview and architecture](https://github.com/Disease-Prediction-ASET26/disease-prediction-docs/tree/main/project).
- [Lab work and models](https://github.com/Disease-Prediction-ASET26/disease-prediction-docs/tree/main/organizatorial).
- [Shared contribution and release process](https://github.com/Disease-Prediction-ASET26/disease-prediction-docs/tree/main/project/contributing).
