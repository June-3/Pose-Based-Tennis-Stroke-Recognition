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

The final report is [`Tennis_Stroke_Recognition.ipynb`](Tennis_Stroke_Recognition.ipynb);
all training and evaluation code lives there and imports the model package
[`FinalProject/`](FinalProject).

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
└── models/                   Model A (BiLSTM), Model B (R(2+1)D-18), baselines
scripts/prepare_manifest.py   scan dataset + build manifest and split
scripts/prepare_features.py   cache pose features (and optionally video frames)
tests/test_data_pipeline.py   CPU-only smoke test (synthetic dataset tree)
tests/test_features.py        CPU-only smoke test (synthetic arrays, needs numpy)
Tennis_Stroke_Recognition.ipynb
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
uv sync --extra cpu     # laptop / CI (CPU-only smoke tests)
uv sync --extra cuda    # GPU machine (Tesla T4, CUDA 12.6)
```

Prefix commands with `uv run` (e.g. `uv run python scripts/prepare_manifest.py`)
to use the locked environment, or `source .venv/bin/activate` once.

Model B downloads Kinetics-400 weights from `download.pytorch.org` on first
use, and MediaPipe ships its pose model inside the wheel, so both need network
access once (or a pre-populated `torch` cache).

## 3. Build the manifest and split (cheap, seconds)

```bash
python scripts/prepare_manifest.py --root data/THETIS
```

Outputs `data/manifest.csv` and `data/splits/player_split_seed42.json`, and
prints the per-class counts plus the split summary. The split is built at the
**player** level so no subject appears in two splits, and it is greedy
class-balanced so all 12 classes are present in train, val and test.

## 4. Cache pose features (one pass over the dataset, minutes to ~1 h)

```bash
python scripts/prepare_features.py --kind pose --workers 4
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
python tests/test_data_pipeline.py     # or: pytest tests -q
python tests/test_features.py          # needs numpy
```

The first fabricates a THETIS-shaped directory of empty `.avi` files and checks
the scanner, the split (disjoint, reproducible, class coverage) and the
manifest round-trip. The second checks the numeric building blocks on synthetic
arrays: hip normalisation, interpolation of missed detections, resampling to
64×99, rotation / time-stretch bounds, uniform frame sampling, resize,
Kinetics normalisation and both cache round-trips.

## 6. Training and evaluation

Training is executed on the GPU machine (single Tesla T4, 8 GB) by running
[`Tennis_Stroke_Recognition.ipynb`](Tennis_Stroke_Recognition.ipynb) top to
bottom. This repository is the code-construction workspace: it does not run
networks.

## Status

Milestones M0–M6 are tracked in `requirement.md` (local-only notes file, not
committed to GitHub).
