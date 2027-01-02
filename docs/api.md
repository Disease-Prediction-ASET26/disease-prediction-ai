# Prediction HTTP API

Run commands from this repository root with the Python environment active. Install dependencies with
[the development guide](development.md) and prepare the classifier with
[the training guide](training.md).

## Start and check the API

```bash
uvicorn prediction_service.api:app --reload --no-access-log --ws none
```

Open `http://localhost:8000/docs` for the generated request and response schemas. The
[service source](../prediction_service/) defines the exact validation and response models.

| Method | Route               | Purpose                                                            |
| ------ | ------------------- | ------------------------------------------------------------------ |
| GET    | `/health`           | Check that the process is responding.                              |
| GET    | `/ready`            | Load classifier and parser assets and report readiness.            |
| POST   | `/predict`          | Parse symptoms, check red flags, and return a prediction response. |
| POST   | `/predict/followup` | Apply an answer and return an updated ranking or question.         |
| POST   | `/map-symptoms`     | Map text to canonical symptoms without classification.             |
| POST   | `/red-flags/check`  | Check text or explicit symptoms against red-flag rules.            |
| GET    | `/diseases/{name}`  | Read a description and precautions from the knowledge base.        |

From another terminal, with the service running locally:

```bash
curl --fail http://localhost:8000/ready
curl --fail http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"I have itching and a skin rash."}'
```

A successful readiness check does not validate prediction quality. A missing classifier prevents
prediction. Invalid or unsupported text returns a validation error. Text endpoints accept at most
8,192 characters and reject text beyond the parser's 512-token window, including special tokens.

## Runtime configuration

| Variable                      | Local default or role                                                                    |
| ----------------------------- | ---------------------------------------------------------------------------------------- |
| `DISEASE_MODEL_PATH`          | `models/best.joblib`; trusted classifier path.                                           |
| `DISEASE_KNOWLEDGE_PATH`      | Optional knowledge JSON override.                                                        |
| `DISEASE_DESCRIPTION_PATH`    | `data/symptom_Description.csv`; fallback description source.                             |
| `DISEASE_PRECAUTION_PATH`     | `data/symptom_precaution.csv`; fallback precaution source.                               |
| `DISEASE_ASSOCIATIONS_PATH`   | Optional symptom-association JSON override. Runtime images set `/app/associations.json`. |
| `DISEASE_DATASET_PATH`        | `data/dataset.csv`; fallback association source.                                         |
| `DISEASE_FOLLOWUP_THRESHOLD`  | `0.80`; confidence threshold for ending follow-up.                                       |
| `DISEASE_FOLLOWUP_MAX_ROUNDS` | `5`; maximum follow-up questions.                                                        |

Knowledge loads from an explicit JSON path, then the committed root `disease_knowledge.json`, then
the description and precaution CSVs, then an empty knowledge base. Predictions can still run without
descriptions.

Associations load from an explicit path, then root `associations.json`, then the dataset, then an
empty table. An empty table disables question selection. Deployed runtime images contain the two
committed JSON assets and do not ship the raw dataset.

## Adaptive follow-up questions

The response can set `needs_follow_up` and return a yes/no question. The caller sends confirmed
symptoms, denied symptoms, the latest answer, and rounds used to `/predict/followup`. The service
re-ranks the conditions and either asks a new question or ends the loop. It does not store a patient
session.

The Java backend keeps this state for the web app. Follow the generated schema for exact fields.
Changing confidence or round settings changes question selection; it does not demonstrate clinical
accuracy.

## Supporting assets

Training regenerates `associations.json`. Regenerate the knowledge JSON after changing its CSV
inputs:

```bash
python -m prediction_service.knowledge
```

Review and commit the aggregate JSON assets when their source data changes. Keep raw datasets out of
the image and Git. See [containers](containers.md) and [telemetry](observability.md) for deployment
settings and instrumentation.
