# StrokeSense: Pose-Based Tennis Stroke Recognition

ENSF 519 Final Project, Group #17 — Hamza Amar, Qasim Amar, Justin Wang.

A 12-class tennis stroke classifier on [THETIS](https://github.com/THETIS-dataset/dataset)
comparing a lightweight pose model against a spatio-temporal video model:

| | Model A (pose) | Model B (video) |
|---|---|---|
| Input | MediaPipe Pose, 33 landmarks/frame → 64×99 sequence | 16 RGB frames @ 112×112 |
| Network | 2-layer BiLSTM, 128 units, dropout 0.3, from scratch | R(2+1)D-18, Kinetics-400 pretrained, new 12-class head |
| Training | Adam, lr 1e-3, mixup (α 0.2), early stopping on val macro-F1 | head-only (lr 1e-3), then last block at lr 1e-4 |

Evaluation: accuracy, macro F1, confusion matrix, inference latency, on a
player-level (70/15/15) split. Baselines: random guessing (8.3%) and a Random
Forest on keypoint summary statistics.

The walkthrough is five numbered notebooks that import the model package
[`FinalProject/`](FinalProject) and run one stage each:
[`00_data`](00_data.ipynb) · [`01_model_a`](01_model_a.ipynb) ·
[`02_model_b`](02_model_b.ipynb) · [`03_evaluation`](03_evaluation.ipynb) ·
[`04_improvements`](04_improvements.ipynb) (fusion + overfitting ablation).
The written report is [`report/report.pdf`](report/report.pdf).

## Results (held-out test split: 288 clips, 8 unseen players)

| Model | Params | Train time | Accuracy | Macro-F1 | Family acc. |
|---|---|---|---|---|---|
| Random guess | – | – | 9.0% | 0.090 | – |
| Random Forest (pose stats) | – | 10 s | 51.4% | 0.507 | 68.8% |
| A: BiLSTM, base recipe | 0.63M | ≈6 min | 54.5% | 0.530 | 74.7% |
| A: BiLSTM + mixup (final) | 0.63M | ≈6 min | 57.6% | 0.565 | 72.6% |
| B: R(2+1)D-18 | 31.3M | ≈40 min | 54.2% | 0.536 | 70.1% |
| A (mixup) + B late fusion | 31.9M | – | **59.0%** | **0.581** | **74.7%** |

Single RTX 3070 (8 GB). The numbers live in [`results/results.json`](results/results.json)
and the ablation (6 recipes × 3 seeds) in [`results/ablation/summary.json`](results/ablation/summary.json).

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
├── training.py               shared train loop (early stopping, mixup, per-epoch checkpoints + resume)
├── evaluate.py               shared scorer: accuracy, macro-F1, confusion matrix, latency
└── checkpoints/              trained weights: pose.pt, pose_base.pt (in git), video.pt (release download)
scripts/prepare_manifest.py   scan dataset + build manifest and split
scripts/prepare_features.py   cache pose features (and optionally video frames)
scripts/run_experiments.py    train + score random, forest, Model A, Model B -> results/results.json
scripts/ablate_overfitting.py Model A overfitting ablation (5 regularisers x 3 seeds)
scripts/make_report_figures.py, build_report_pdf.py, build_report_docx.py   rebuild the report
results/                      results.json + ablation/ (the numbers in the report)
outputs/history_*.json        per-epoch training histories (Fig. 1 of the report)
report/                       report.html (source), report.pdf, report.docx, figures/
tests/test_*.py               CPU smoke tests (synthetic data; skip on missing deps)
00_data / 01_model_a / 02_model_b / 03_evaluation / 04_improvements .ipynb   stage-by-stage walkthrough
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
uv sync --extra cuda    # GPU machine (we used one RTX 3070, 8 GB; CUDA 12.6)
```

Prefix commands with `uv run` (e.g. `uv run python scripts/prepare_manifest.py`)
to use the locked environment, or `source .venv/bin/activate` once.

Model B downloads Kinetics-400 weights from `download.pytorch.org` on first
use, and the MediaPipe Pose Landmarker downloads its `pose_landmarker_lite.task`
model into `data/mediapipe/` on first use, so both need network access once.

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
uv run --with pytest python -m pytest tests -q    # or run any tests/test_*.py directly
```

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

Run on the GPU machine (we used a single RTX 3070, 8 GB) after steps 1–4:

```bash
uv run python scripts/check_data.py --root data/THETIS --workers 4   # optional: data-quality audit
uv run python scripts/run_experiments.py                            # random, forest, Model A, Model B
```

`run_experiments.py` trains all models, scores them identically through
`FinalProject.evaluate` on the held-out test split, and writes
`results/results.json` (accuracy, macro-F1, per-class, latency) plus one
confusion matrix per model under `outputs/`. Final weights go to
`FinalProject/checkpoints/{pose,video}.pt`, and training saves a checkpoint every
epoch, so an interrupted run resumes where it stopped. Use `--models pose` (etc.)
to run a subset. The same flow can be run stage-by-stage in the notebooks
[`00_data`](00_data.ipynb) → [`01_model_a`](01_model_a.ipynb) →
[`02_model_b`](02_model_b.ipynb) → [`03_evaluation`](03_evaluation.ipynb).

Then the improvements and the report:

```bash
uv run python scripts/ablate_overfitting.py          # 6 recipes x 3 seeds (~2 h) -> results/ablation/
uv run jupyter nbconvert --to notebook --execute --inplace 04_improvements.ipynb   # late fusion row
uv run python scripts/make_report_figures.py         # report/figures/*.png
uv run --with pypdf python scripts/build_report_pdf.py
```

## 7. Use the trained weights (no training needed)

Model A's weights are in the repository (`FinalProject/checkpoints/pose.pt`, final
mixup model; `pose_base.pt`, base recipe). Model B's `video.pt` (125 MB) is over
GitHub's file limit, so download it from the release:

```bash
curl -L -o FinalProject/checkpoints/video.pt https://github.com/June-3/Pose-Based-Tennis-Stroke-Recognition/releases/download/v1.0/video.pt
```

Load them with:

```python
import torch
from FinalProject import config
from FinalProject.models import bilstm, r2plus1d
model_a = bilstm.PoseBiLSTM()
model_a.load_state_dict(torch.load(config.CHECKPOINT_DIR / "pose.pt", map_location="cpu"))
model_b = r2plus1d.build_r2plus1d(pretrained=False)
model_b.load_state_dict(torch.load(config.CHECKPOINT_DIR / "video.pt", map_location="cpu"))
```

`03_evaluation` and `04_improvements` load these files, so they run without retraining.

## Attribution

- **Dataset:** THETIS — Gourgari et al., "THETIS: Three Dimensional Tennis
  Shots, a Human Action Dataset," CVPR Workshops 2013
  (<https://github.com/THETIS-dataset/dataset>). Not redistributed here.
- **Pose estimation:** Google MediaPipe Pose Landmarker.
- **Model B backbone:** torchvision R(2+1)D-18, pretrained on Kinetics-400
  (Tran et al., CVPR 2018).
- **Methods:** mixup (Zhang et al., ICLR 2018); label smoothing (Szegedy et al., CVPR 2016).
- **Libraries:** PyTorch, torchvision, scikit-learn, OpenCV, NumPy, matplotlib, MediaPipe, uv.
- **AI tool use:** parts of the code scaffolding, tests, figure scripts, documentation
  and report drafting were produced with the assistance of an AI coding assistant
  (Claude); all outputs were reviewed, run and verified by the authors.

## Status

Complete: data pipeline, both models, baselines, training, evaluation, overfitting
ablation, late fusion and the report. All 40 unit tests pass
(`uv run --with pytest python -m pytest tests -q`).
