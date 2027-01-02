# Install and test the prediction service

Run commands from this repository root unless a step gives another directory.

## Installation

Requires Python 3.11–3.13.

On Linux or macOS:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` instead of the shell activation
command above.

The scispaCy NER model is not on PyPI — install it from its release URL:

```powershell
pip install "https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz"
```

The released runtime image includes pinned ClinicalBERT and MiniLM weights. Local Python runs that
do not set model paths load the models from Hugging Face on first use and use the normal local
cache. Training records the dataset checksum in the classifier manifest.

## Tests

The suite lives in [tests](../tests/). Parser tests replace heavy language models with fakes.
Classifier tests fit small in-memory fixtures. Shell-script tests need Bash. Use CI for the current
results and counts.

```powershell
python -m pytest tests
```

With branch coverage on the parser:

```powershell
python -m pytest tests --cov=prediction_service.parser --cov-branch --cov-report=term-missing
```

### How mocking works

`tests/conftest.py` installs fake modules into `sys.modules` so the lazy imports inside the parser
resolve to lightweight stand-ins:

| Fixture                      | Replaces                      | Lets a test control                                        |
| ---------------------------- | ----------------------------- | ---------------------------------------------------------- |
| `fake_transformers`          | `transformers`                | the NER spans the pipeline returns                         |
| `fake_spacy`                 | `spacy` + `negspacy.negation` | which entities NegEx marks negated                         |
| `fake_sentence_transformers` | `sentence_transformers`       | cosine scores per query (to sit above/below the threshold) |
| `no_sentence_transformers`   | forces import failure         | the RapidFuzz fallback path                                |

It also provides `Fake*` implementations of the three protocols (`FakeExtractor`,
`FakeNegationDetector`, `FakeLinker`) for testing the orchestrator in isolation, plus `make_entity`
/ `make_link` builders and a `tiny_vocab` fixture.

### What is covered

- **Orchestration** — weighted vector assembly, negated spans filtered before linking, raw text
  forwarded to each stage, default 131-symptom vocabulary.
- **Edge cases** — empty string, text with no medical entities, text with only negated entities,
  phrases that barely pass vs. fail the similarity threshold.
- **Data types** — `numpy_vector()` is a 1-D `int8` (and `bool`) ndarray whose length matches the
  vocabulary; `binary_vector()` is 0/1.
- **Each component** — ClinicalBERT span filtering and sub-word merging config, NegEx overlap logic
  and pipe registration, keyword-detector cues and scope terminators, semantic/fuzzy thresholds,
  de-duplication, and the dependency-missing fallbacks.

---
