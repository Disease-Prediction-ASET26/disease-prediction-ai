# Prediction pipeline and Python interfaces

Run commands from this repository root unless a step gives another directory.

## Pipeline

```mermaid
flowchart TD
  Text[Symptom text] --> Extract[Extract candidate symptom spans]
  Extract --> Negation[Remove negated spans]
  Negation --> Link[Link to canonical symptoms]
  Link --> Vector[Build severity-weighted feature vector]
  Link --> Entries[Build symptom entries]
  Entries --> Classifier[Selected classifier strategy]
  Classifier --> Ranked[Ranked predictions]
```

### Step 1 — Symptom extraction (NER)

`ClinicalBertExtractor` wraps a Hugging Face token-classification pipeline (default
`samrawal/bert-base-uncased_clinical-ner`). It keeps spans labelled `problem` above a score
threshold.

The pipeline uses `aggregation_strategy="first"` so sub-word tokens are merged back into whole
words. (`"simple"` was found to split words like _sneezing_ into `s` / `##nee` / `##zing`, which
then failed to link — `"first"` reassembles them.)

### Step 2 — Negation detection

`NegspacyNegationDetector` runs NegEx (via negspacy) over the **full sentence**, then marks any
extracted span that overlaps a negated entity. Negated spans are removed **before** linking, so a
negated symptom ("no headache") can never leak into the feature vector.

Stop words are deliberately **not** removed — tokens like _no_, _without_, and _except_ are exactly
what NegEx keys off.

Prediction and symptom-parsing endpoints accept at most 8,192 characters and reject text that
exceeds ClinicalBERT's 512-token input window. The token count includes special tokens. Requests are
rejected before NER inference, so a symptom near the end of a long description is never silently
dropped. The same limits apply to `/predict`, `/map-symptoms`, and free-text `/red-flags/check`.

A dependency-free `KeywordNegationDetector` is provided as a fallback for environments without the
scispaCy model (useful for tests and quick local runs).

### Step 3 — Entity linking

`SemanticEntityLinker` maps each affirmed phrase to the closest canonical Kaggle symptom:

1. **Semantic** — `SentenceTransformer("all-MiniLM-L6-v2")` embeddings + cosine similarity. Accepted
   if the best score ≥ `semantic_threshold` (default 0.45).
2. **Fuzzy fallback** — RapidFuzz `token_set_ratio` when the semantic score is too low or
   sentence-transformers is unavailable. Accepted if the score ≥ `fuzzy_threshold` (default 70).

Matching is done against a normalised view of the vocabulary, but the **exact** canonical string is
emitted so the vector stays aligned to the training columns.

### Step 4 — Feature vector

The vector holds, for each vocabulary symptom in order, the Kaggle
[`Symptom-severity.csv`](https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset)
weight (1–7) if the symptom is active, else 0.

- `ParseResult.feature_vector` — `list[int]`, severity-weighted (default).
- `ParseResult.binary_vector()` — `list[int]`, plain 0/1 presence.
- `ParseResult.numpy_vector(dtype="int8")` — 1-D `numpy.ndarray` (also `dtype="bool"`), length ==
  vocabulary length.

> **Training note:** the classifier must be trained with the **same** encoding the parser emits. If
> you train on severity-weighted features, keep `feature_vector`; if you train on one-hot presence,
> use `binary_vector()`.

---

## Classifier

`prediction_service/classifier.py` turns the parser's feature vector into a ranked list of diseases.
It uses the **Strategy** pattern so models are interchangeable, all sharing one feature space
(severity-weighted vectors aligned to `CANONICAL_SYMPTOMS`).

The Kaggle dataset is almost perfectly separable, so several classic models can achieve high
held-out scores. Those scores do not establish clinical performance. Four strategies are provided:

| Strategy               | Estimator                | Notes                                                   |
| ---------------------- | ------------------------ | ------------------------------------------------------- |
| `RandomForestStrategy` | `RandomForestClassifier` | Strong default; robust, supports probability estimates. |
| `KNNStrategy`          | `KNeighborsClassifier`   | Simple, competitive on this separable data.             |
| `DecisionTreeStrategy` | `DecisionTreeClassifier` | Interpretable; near-perfect here.                       |
| `NaiveBayesStrategy`   | `GaussianNB`             | Fast baseline.                                          |

All extend `SklearnStrategy`, which handles the shared plumbing: encoding entries into feature
vectors (`features.encode_entries`), fitting, and ranking class probabilities into
`DiseasePrediction` objects (top-k, default 5).

```python
from prediction_service.classifier import DiseaseClassifier, RandomForestStrategy
from prediction_service.dataset import load_dataset

X, y = load_dataset("dataset.csv")  # Kaggle dataset.csv
strategy = RandomForestStrategy().fit(X, y)

classifier = DiseaseClassifier(strategy)  # swap models with set_strategy(...)
predictions = classifier.predict(entries)  # entries from parser.to_symptom_entries()
```

Any scikit-learn `predict_proba` estimator can be injected
(`RandomForestStrategy(estimator=my_fitted_model)`), and factories in `factory.py`
(`RandomForestFactory`, `KNNFactory`, `DecisionTreeFactory`, `NaiveBayesFactory`) construct the
strategies.

`prediction_service/dataset.py` reads the raw Kaggle `dataset.csv` (one disease per row, `Symptom_N`
columns) into the same severity-weighted matrix the parser emits, so training and inference share
one encoding. The CSV is **not** bundled — download it from Kaggle and pass its path to
`load_dataset`.

### Probability calibration

Raw `predict_proba` scores from tree ensembles rank correctly but aren't well-calibrated — the
numbers don't behave like true probabilities. `CalibratedStrategy` (`classifier.py`) wraps any other
strategy's estimator in scikit-learn's `CalibratedClassifierCV` (`"sigmoid"` / Platt scaling by
default, or `"isotonic"`) to adjust the scores attached to each `DiseasePrediction` using
calibration data. It presents the same interface as any other strategy, so it drops straight into
`DiseaseClassifier`, the pipeline, persistence, and the training script.

```python
from prediction_service.classifier import CalibratedStrategy, RandomForestStrategy

strategy = CalibratedStrategy(RandomForestStrategy(), method="sigmoid", cv=3)
strategy.fit(X, y)
```

By default, `train.py` calibrates the selected strategy before writing `best.joblib` when the data
supports calibration. See [training](training.md) for fallback behavior and the saved manifest.

### Explanations

`prediction_service/explanation.py` attributes a prediction to the symptoms that drove it.
`ExplanationGenerator` reads the estimator's `feature_importances_` (tree models) or `coef_` (linear
models) — unwrapping the calibration wrapper when present — and keeps only the symptoms that are
_active_ in the input, producing an `Explanation` (a short `summary` plus normalised
`contribution_weights` per symptom).

Enable it per strategy with `.with_explanations()`; each `DiseasePrediction` then carries an
`explanation`. **The API enables this by default**, so every `/predict` result includes the driving
symptoms (see [HTTP API](api.md)).

```python
strategy = RandomForestStrategy().fit(X, y).with_explanations()
prediction = DiseaseClassifier(strategy).predict(entries)[0]
prediction.explanation.summary  # "Fungal infection is driven mainly by: itching, ..."
prediction.explanation.contribution_weights  # {"itching": 0.49, "nodal_skin_eruptions": 0.31, ...}
```

---

## End-to-end pipeline

`prediction_service/pipeline.py` routes **free text straight through to ranked predictions**, wiring
the NLP parser into a trained classifier:

```
free text
  -> SymptomParser.parse(text)          NER + negation + linking
  -> ParseResult.to_symptom_entries()   SymptomEntryDTO[]
  -> DiseaseClassifier.predict(entries) ranked DiseasePrediction[]
  -> PredictionResult
```

```python
from prediction_service.classifier import RandomForestStrategy
from prediction_service.dataset import load_dataset
from prediction_service.pipeline import PredictionPipeline

X, y = load_dataset("dataset.csv")
strategy = RandomForestStrategy().fit(X, y)

pipeline = PredictionPipeline(strategy)  # or pass a DiseaseClassifier
result = pipeline.predict("I have a high fever and a cough, but no headache.")

for p in result.predictions:
    print(p.rank, p.disease_name, round(p.probability, 3))
```

Both stages are injectable — pass a custom `SymptomParser`
(`PredictionPipeline(strategy, parser=my_parser)`) to swap the NLP components, and
`pipeline.parse(text)` exposes the NLP stage alone for inspection.

---

## Vocabulary

`prediction_service/vocabulary.py` holds `CANONICAL_SYMPTOMS` — the dataset's symptom columns in
order. The raw header has 132 columns but `fluid_overload` appears twice; the duplicate is
collapsed, leaving **131** distinct symptoms. The original dataset spellings (including quirks such
as `spotting_ urination`, `foul_smell_of urine`, `dischromic _patches`) are preserved verbatim so
the vector lines up with the trained model. Train the classifier on the de-duplicated 131-column
matrix to match.

`prediction_service/severity.py` holds the per-symptom Kaggle weights and `weight_for(symptom)`.

---

## Usage

Run the bundled demo (as a module, from the project root):

```powershell
python -m prediction_service.demo_parser
```

The demo prints aggregate extraction counts and vector size only. It does not print the input text
or extracted clinical terms.

Or use the parser directly:

```python
from prediction_service.parser import SymptomParser

parser = SymptomParser()
result = parser.parse("I have a skin rash and sneezing, but no headache and no fever.")

result.active_symptoms()  # ['skin_rash', 'continuous_sneezing']
result.feature_vector  # severity weights, 0 elsewhere (length 131)
result.numpy_vector()  # 1-D int8 ndarray
result.to_symptom_entries()  # list[SymptomEntryDTO] for the classifier
```

### Components are injectable

`SymptomParser` accepts any extractor / negation detector / linker implementing the
`EntityExtractor`, `NegationDetector`, and `EntityLinker` protocols. This keeps the heavy ML imports
lazy and makes the pipeline easy to test or swap:

```python
from prediction_service.parser import SymptomParser, KeywordNegationDetector

parser = SymptomParser(negation_detector=KeywordNegationDetector())
```

---

## Public API (`prediction_service.parser`)

| Symbol                                                  | Kind      | Purpose                                                   |
| ------------------------------------------------------- | --------- | --------------------------------------------------------- |
| `SymptomParser`                                         | class     | Orchestrates the 4-step pipeline.                         |
| `ParseResult`                                           | dataclass | Output: entities, affirmed/negated, linked, vectors.      |
| `ExtractedEntity`                                       | dataclass | A raw NER span (text, label, offsets, score, is_negated). |
| `LinkedSymptom`                                         | dataclass | An affirmed span mapped to a canonical symptom + weight.  |
| `ClinicalBertExtractor`                                 | class     | Step 1 — ClinicalBERT NER.                                |
| `NegspacyNegationDetector`                              | class     | Step 2 — NegEx negation.                                  |
| `KeywordNegationDetector`                               | class     | Step 2 — dependency-free fallback.                        |
| `SemanticEntityLinker`                                  | class     | Step 3 — semantic + fuzzy linking.                        |
| `EntityExtractor` / `NegationDetector` / `EntityLinker` | Protocol  | Injection seams.                                          |

---
