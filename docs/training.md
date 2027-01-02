# Train and release a model

Run commands from this repository root unless a step gives another directory.

## Model training and release

Train all four strategies on the Kaggle dataset and persist them:

```powershell
python -m prediction_service.train --data data/dataset.csv --out models
```

This splits the data (stratified 80/20), prints held-out accuracy for each model, refits the winners
on the full dataset, and writes:

- `models/random_forest.joblib`, `models/knn.joblib`, `models/decision_tree.joblib`,
  `models/naive_bayes.joblib` — each a fitted (uncalibrated) strategy, kept for comparison.
- `models/best.joblib` — the best-scoring model, **calibrated** (see below), and the artifact the
  API loads.
- `models/best.manifest.json` — model version, file and dataset checksums, training scores, source
  revision, and Python/scikit-learn versions.
- `associations.json` (repository root) — the per-disease symptom-frequency table the adaptive
  follow-up loop uses to pick its next question. Committed as a build-time asset and baked into
  deployed images, so the follow-up works without shipping the raw dataset (see
  [Adaptive follow-up questions](api.md#adaptive-follow-up-questions)). Regenerate it elsewhere with
  `--associations-out`.

By default the best model is wrapped in `CalibratedClassifierCV` before being saved as
`best.joblib`, to calibrate scores on the training data. This does not establish clinical accuracy.
Flags:

- `--no-calibrate` — persist the raw best model without calibration.
- `--calibration-method {sigmoid,isotonic}` — calibration method (default `sigmoid`). On datasets
  with too few samples per class for the CV folds, calibration is skipped automatically and the raw
  model is saved.

Review the scores saved in the candidate's manifest. A separable training dataset can give high
held-out scores while missing the noise of patient text. Those scores are not clinical validation.
Check representative parser inputs as well as the classifier before accepting a model.

> The dataset CSV is **not** bundled. Download `dataset.csv` from Kaggle
> ([itachi9604](https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset))
> into `data/`. `prediction_service/persistence.py` handles load/save of the strategies via
> **joblib**, and also provides a versioned `ModelStore` (model registry with metadata + an
> active-version pointer) when you need to keep and promote several trained models.

For a deployable model, train with the same pinned AI environment used by the runtime image. On
Linux or macOS, `scripts/train-model.sh` builds that environment and writes the model and manifest
under the ignored `models/` directory. It requires a clean AI source checkout so the recorded commit
is accurate. Training runs on the workstation; it does not run in the API container or in k3s.

### Review and publish a model

Train and review a candidate on your workstation. The release workflow never trains a model. It
copies the exact classifier from a digest-pinned runtime image, checks its manifest and checksum,
then builds an image for each CPU architecture. CI uses the root `VERSION` file as the initial
Semantic Version seed. It then calculates production versions from Conventional Commits since the
latest release tag. Documentation commits do not create a release. See the
[shared CI guides](https://github.com/Disease-Prediction-ASET26/disease-prediction-ci/tree/main/docs)
for version rules and publishing behavior.

The workflow publishes `X.Y.Z` from `main` and `X.Y.Z-dev.g<7-character-commit>.<run-id>.<attempt>`
from `develop`. Runtime images are deployed as
`ghcr.io/disease-prediction-aset26/disease-prediction-ai-runtime:<tag>@sha256:<digest>`. The tag
identifies the release; the digest pins the exact image index. The Proxmox runtime and its AI base
currently build Linux AMD64. To restore ARM64, add it in both `.github/workflows/ci.yml` and the
`architectures` platform selection step in `.github/workflows/publish-model-runtime.yml`, then
verify both images and the target nodes before deployment. The workflow refuses to retarget an
existing tag to different content. It does not publish model-runtime images for pull requests; the
shared AI base image workflow handles its own pull-request previews and cleanup.

1. Commit the AI code that produced the model. Put the Kaggle CSV in the local `data/` directory. Do
   not commit the dataset or model files.
2. From the AI repository on Linux or macOS, run:

   ```bash
   ./scripts/train-model.sh
   ```

   Review the held-out scores in `models/best.manifest.json` and check the model with representative
   inputs. Record its full SHA-256:

   ```bash
   sha256sum models/best.joblib
   ```

3. Package the reviewed local files as a candidate image, following
   [Publish a trained model runtime](containers.md#publish-a-trained-model-runtime). Record the
   candidate image digest and the classifier SHA-256. The candidate image can contain one CPU
   architecture: the release workflow uses it only as an immutable source for the classifier.
4. Update `model-release-dev.json` with the candidate image digest and the classifier SHA-256. Open
   and merge a pull request into `develop`. The successful develop CI run passes its SemVer-tagged,
   digest-pinned base image directly to the model-runtime workflow. It builds, scans, and runs an
   offline prediction on each enabled native runner. It publishes a SemVer-tagged image index and
   opens a GitOps pull request for the Proxmox dev deployment. The workflow merges the update after
   GitOps validation and secret scanning pass. Argo CD then deploys the image.
5. After the team accepts the dev image for production, update `model-release-prod.json` with the
   accepted dev runtime image digest and classifier SHA-256. Merge the change into `develop`, then
   promote it to `main` in a pull request. Successful CI on `main` triggers the production runtime
   workflow, which builds the production image and merges its GitOps update after the checks pass.

The workflow requires a GitHub App installed on `disease-prediction-gitops` with Contents and Pull
requests write access. Set `GITOPS_CLIENT_ID` to the app Client ID and `GITOPS_APP_PRIVATE_KEY` to
its complete PEM key as Actions secrets in this repository. The classifier source and base images
are pinned by digest. The output image uses a SemVer tag and its verified index digest in the GitOps
manifest; the workflow records the full reference in its run summary. Subsequent changes merged into
`develop` rebuild the dev runtime as part of that CI run. Changes promoted to `main` rebuild the
production runtime after main CI completes. Both paths use the base image from the matching CI
revision. To rerun a release manually, select the matching branch and channel and supply the base
image from that branch's current CI run. Each enabled image architecture must match the current
source revision. The source runtime image and classifier checksum must match the environment's
release file. Releases for each environment run one at a time, and pending releases wait in a queue.
A failed GitOps check leaves its pull request open for inspection. The workflow refuses to deploy an
outdated source revision. Keep the pinned classifier source images and any images needed for
rollback in GHCR. Deleting a pinned source prevents later releases.

The runtime image contains the trained classifier and pinned ClinicalBERT and MiniLM inference
assets. `/ready` loads these local files before the pod receives prediction traffic. The deployed
image runs in Hugging Face offline mode, so startup does not need Hub access or a writable model
cache. Building the image downloads the two model snapshots at the revisions in `model-assets.json`;
the artifact manifest and image digest identify the classifier and model asset set. This downloads
inference weights during image build. It does not train the models.

---
