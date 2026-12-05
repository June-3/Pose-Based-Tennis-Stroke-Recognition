# StrokeSense: Pose-Based Tennis Stroke Recognition

ENSF 519 Final Project, Group #17 — Hamza Amar, Qasim Amar, Justin Wang.

A 12-class tennis stroke classifier on [THETIS](https://github.com/THETIS-dataset/dataset)
comparing a lightweight pose model against a spatio-temporal video model:

| | Model A (pose) | Model B (video) |
|---|---|---|
| Input | MediaPipe Pose, 33 landmarks/frame → 64×99 sequence | 16 RGB frames @ 112×112 |
| Network | 2-layer BiLSTM, 128 units, dropout 0.3, from scratch | R(2+1)D-18, Kinetics-400 pretrained, new 12-class head |
| Training | Adam, lr 1e-3, early stopping | head-only, then last block at lr 1e-4 |

Evaluation: accuracy, macro F1, confusion matrix, inference latency, on a
player-level (70/15/15) split. Baselines: random guessing (8.3%) and a Random
Forest on keypoint summary statistics.

The walkthrough is four numbered notebooks that import the model package
[`FinalProject/`](FinalProject) and run one stage each:
[`00_data`](00_data.ipynb) · [`01_model_a`](01_model_a.ipynb) ·
[`02_model_b`](02_model_b.ipynb) · [`03_evaluation`](03_evaluation.ipynb).

## Repository layout

```
FinalProject/                 model package imported by the notebooks
├── config.py                 paths, class table, split ratios, hyper-parameters
├── utils.py                  seeding, logging, JSON/CSV helpers
├── data/                     dataset manifest, split and input pipelines
│   ├── thetis.py             scan VIDEO_RGB/ -> clip manifest
│   ├── splits.py             player-level 70/15/15 split
│   ├── video_io.py           OpenCV frame decoding (shared by both models)
│   ├── pose_features.py      MediaPipe -> hip-centred (T, 99) + augmentation
│   └── video_clips.py        16-frame sampler, resize, rotation, Kinetics norm
├── models/                   Model A (BiLSTM), Model B (R(2+1)D-18), baselines
└── checkpoints/              saved weights from run_experiments.py (git-ignored)
scripts/prepare_manifest.py   scan dataset + build manifest and split
scripts/prepare_features.py   cache pose features (and optionally video frames)
tests/test_*.py               CPU smoke tests (synthetic data; skip on missing deps)
tests/run_all.py              run every test suite without pytest
00_data / 01_model_a / 02_model_b / 03_evaluation .ipynb   stage-by-stage walkthrough
pyproject.toml / uv.lock      dependencies and pinned lockfile (uv)
```

## 1. Get the dataset

THETIS is not redistributed with this repository. Clone it **on the GPU
machine** (several GB, never into git):

```bash
git clone https://github.com/THETIS-dataset/dataset.git data/THETIS
```

The layout expected by the scanner:

```
data/THETIS/VIDEO_RGB/<class>/p<player>_<action>_<sequence>.avi
```

with the 12 class folders `backhand, backhand2hands, backhand_slice,
backhand_volley, flat_service, forehand_flat, forehand_openstands,
forehand_slice, forehand_volley, kick_service, slice_service, smash`
(1,980 clips = 55 players × 12 classes × 3 takes). File names use short action
tokens such as `p12_bslice_3.avi`; both spellings are accepted.

## 2. Environment

Dependencies are managed with [uv](https://docs.astral.sh/uv/) (`pyproject.toml`
+ `uv.lock`). Pick the torch build for the machine:

```bash
uv venv --python 3.12 --managed-python   #initialize repository with required python version
uv sync --extra cpu     # laptop / CI (CPU-only smoke tests)
uv sync --extra cuda    # GPU machine (Tesla T4, CUDA 12.6)
```

Prefix commands with `uv run` (e.g. `uv run python scripts/prepare_manifest.py`)
to use the locked environment, or `source .venv/bin/activate` once.

Python 3.12 is required (pinned in `.python-version`; `uv sync` installs it
automatically). Model B downloads the Kinetics-400 weights from
`download.pytorch.org` on first use, and MediaPipe Pose Landmarker downloads its
`pose_landmarker_lite.task` asset into `data/mediapipe/` unless it is already
there, so both need network access once (or pre-populated `torch` and
`data/mediapipe` caches).

## 3. Build the manifest and split (cheap, seconds)

```bash
uv run python scripts/prepare_manifest.py --root data/THETIS
```

Outputs `data/manifest.csv` and `data/splits/player_split_seed42.json`, and
prints the per-class counts plus the split summary. The split is built at the
**player** level so no subject appears in two splits, and it is greedy
class-balanced so all 12 classes are present in train, val and test.

## 4. Cache pose features (one pass over the dataset, minutes to ~1 h)

```bash
uv run python scripts/prepare_features.py --kind pose --workers 4
```

Writes one `data/cache/pose/<clip_id>.npz` per clip holding the hip-centred,
torso-scaled landmark sequence (variable length, 99 features/frame) plus the
per-frame detection mask. The script is resumable: clips already cached are
skipped unless `--force` is given, and failures are listed in
`data/cache/prepare_features_summary.json`. Use `--limit 20` for a smoke run.

Model B decodes its 16 frames on the fly while training, so `--kind video`
(which caches 16×112×112 uint8 frames, ~1.2 GB for the full dataset) is only
worth it when the footage sits on slow storage.

## 5. Smoke tests (no dataset, no GPU)

```bash
uv run python tests/run_all.py           # every suite, no pytest required
uv run python tests/test_features.py     # or a single suite on its own
```

`run_all.py` spawns each `tests/test_*.py` in turn and prints one PASS / SKIP /
FAIL line per suite. Pytest is optional: `uv add --dev pytest` if you prefer
`uv run python -m pytest tests -q`.

Every suite runs on fabricated/synthetic data (no THETIS download), and each
one skips cleanly when an optional dependency (torch, sklearn, mediapipe) is
absent, so the pure-numpy checks pass anywhere:

- `test_data_pipeline` — scanner, player split, manifest round-trip (uses the
  real `p<id>_<token>_s<take>.avi` name format).
- `test_features` — hip normalisation, missed-detection interpolation, 64×99
  resampling, augmentation bounds, frame sampling/resize, Kinetics norm, caches.
- `test_datasets` / `test_baselines` / `test_evaluate` / `test_training` /
  `test_models` — the serving DataLoaders, the baselines, the metrics, the
  training loop and both models' forward/shape contracts.

## 6. Reproduce the results table

Run on the GPU machine (single Tesla T4, 8 GB) after steps 1–4:

```bash
uv run python scripts/check_data.py --root data/THETIS --workers 4   # optional: data-quality audit
uv run python scripts/run_experiments.py --num-workers 8             # random, forest, Model A, Model B
```

`run_experiments.py` trains all models, scores them identically through
`FinalProject.evaluate` on the held-out test split, and writes
`results/results.json` (accuracy, macro-F1, per-class, latency) plus one
confusion matrix per model under `outputs/`. Model A and Model B weights are
saved to `FinalProject/checkpoints/` (`pose_bilstm.pt`, `r2plus1d18.pt`) together
with a small `.json` sidecar holding the seed, class order and test metrics; the
directory is git-ignored, so pass `--no-checkpoints` if you do not want the files
written. Use `--models pose` (etc.) to run a subset. Model B decodes only the 16
sampled frames of each clip (seek, not the whole video), so `--num-workers`
should be close to the number of CPU cores (8 is a good start); the notebook
uses the same setting with `VIDEO_TRAIN.batch_size = 16`. The same flow can be run stage-by-stage in the notebooks
[`00_data`](00_data.ipynb) → [`01_model_a`](01_model_a.ipynb) →
[`02_model_b`](02_model_b.ipynb) → [`03_evaluation`](03_evaluation.ipynb).

## Attribution

- **Dataset:** THETIS — Gourgari et al., "THETIS: Three Dimensional Tennis
  Shots, a Human Action Dataset," CVPR Workshops 2013
  (<https://github.com/THETIS-dataset/dataset>). Not redistributed here.
- **Pose estimation:** Google MediaPipe Pose Landmarker.
- **Model B backbone:** torchvision R(2+1)D-18, pretrained on Kinetics-400
  (Tran et al., CVPR 2018).
- **Libraries:** PyTorch, torchvision, scikit-learn, OpenCV, NumPy, matplotlib.
- **AI tool use:** parts of the scaffolding, tests and documentation were drafted
  with the assistance of an AI coding assistant and reviewed by the authors.

## Status

Data pipeline, player split, feature pipelines, serving DataLoaders, baselines,
both models, the shared training loop and the evaluation/metrics are implemented
and unit-tested. The headline numbers are produced by `run_experiments.py` on
the GPU machine (see §6). Milestones are tracked in `requirement.md` (local-only).
