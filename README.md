# StrokeSense: Pose-Based Tennis Stroke Recognition

ENSF 519 Final Project, Group #17: Hamza Amar, Qasim Amar, Justin Wang.

We classify 12 tennis strokes from the THETIS dataset and compare two models:

| | Model A (pose) | Model B (video) |
|---|---|---|
| Input | MediaPipe Pose, 33 landmarks per frame, resampled to 64 x 99 | 16 RGB frames at 112 x 112 |
| Network | 2-layer BiLSTM (128 units, dropout 0.3), trained from scratch | R(2+1)D-18 pretrained on Kinetics-400, new 12-class head |
| Training | Adam, lr 1e-3, mixup (alpha 0.2), early stopping on val macro-F1 | head only (lr 1e-3), then last block (lr 1e-4) |

Baselines are random guessing and a Random Forest on pose summary statistics.
All models use the same player-level 70/15/15 split (39/8/8 players), so no
player is in both train and test. The report is in [report/Group17FinalReport.pdf](report/Group17FinalReport.pdf).

## Main results (test split: 288 clips, 8 unseen players)

| Model | Accuracy | Macro-F1 | Family acc. | Produced by |
|---|---|---|---|---|
| Random guess | 9.0% | 0.090 | - | `run_experiments.py --models random` |
| Random Forest (pose stats) | 51.4% | 0.507 | 68.8% | `run_experiments.py --models forest` |
| A: BiLSTM, base recipe | 54.5% | 0.530 | 74.7% | `run_experiments.py --models pose_base` |
| A: BiLSTM + mixup (final) | 57.6% | 0.565 | 72.6% | `run_experiments.py --models pose` |
| B: R(2+1)D-18 | 54.2% | 0.536 | 70.1% | `run_experiments.py --models video` |
| A + B late fusion | 59.0% | 0.581 | 74.7% | `04_improvements.ipynb` |

The numbers are saved in [results/results.json](results/results.json) and the
overfitting ablation (6 recipes x 3 seeds) in
[results/ablation/summary.json](results/ablation/summary.json). Everything was
run on one RTX 3070 (8 GB).

## What is included

| Item | Where |
|---|---|
| Code | `FinalProject/` (package), `scripts/`, notebooks `00`-`04`, `tests/` |
| Trained checkpoints | `FinalProject/checkpoints/pose.pt` (Model A, final), `pose_base.pt` (Model A, base recipe), `video.pt` (Model B, 125 MB) |
| Results | `results/results.json`, `results/ablation/`, `outputs/history_*.json` (training curves) |
| Report | `report/Group17FinalReport.pdf`, figures in `report/figures/` |
| Dataset | Not included (several GB). Download link and script below. |

## Repository layout

```
FinalProject/
  config.py            paths, class names, split ratios, seed, all hyperparameters
  utils.py             seeding, logging, JSON/CSV helpers
  training.py          training loop (early stopping, mixup, checkpoint/resume)
  evaluate.py          accuracy, macro-F1, confusion matrix, latency
  data/                manifest scan, player split, pose and video preprocessing
  models/              baselines.py, bilstm.py (Model A), r2plus1d.py (Model B)
  checkpoints/         trained weights
scripts/
  prepare_manifest.py  scan the dataset, write the manifest and player split
  prepare_features.py  extract and cache MediaPipe pose features
  check_data.py        optional data quality check
  run_experiments.py   train and test every model -> results/results.json
  ablate_overfitting.py  Model A overfitting ablation -> results/ablation/
  make_report_figures.py  regenerate the report figures from results/
00_data.ipynb ... 04_improvements.ipynb   step-by-step notebooks
tests/                 unit tests on synthetic data (no dataset or GPU needed)
```

## 1. Set up the environment

We use [uv](https://docs.astral.sh/uv/) with Python 3.12. `pyproject.toml` and
`uv.lock` pin every package version.

```bash
pip install uv
uv sync --extra cuda    # NVIDIA GPU (CUDA 12.6)
uv sync --extra cpu     # CPU only (enough for tests and loading the checkpoints)
```

Run every command below with `uv run` from the repository root. All paths are
relative to the repo root (set in `FinalProject/config.py`), so it can be
placed anywhere.

The first run needs internet once: Model B downloads the Kinetics-400 weights
from torchvision, and pose extraction downloads `pose_landmarker_lite.task`
into `data/mediapipe/`.

## 2. Download the dataset

THETIS is too large to include, so download it into `data/THETIS`:

```bash
git clone https://github.com/THETIS-dataset/dataset.git data/THETIS
```

The code expects `data/THETIS/VIDEO_RGB/<class>/p<player>_<action>_s<take>.avi`
(12 class folders, 55 players, 1,980 clips).

## 3. Reproduce the main results

```bash
uv run python scripts/prepare_manifest.py --root data/THETIS       # manifest + player split (seconds)
uv run python scripts/prepare_features.py --kind pose --workers 4  # pose cache (up to ~1 h)
uv run python scripts/run_experiments.py                           # all rows except fusion
uv run jupyter nbconvert --to notebook --execute --inplace 04_improvements.ipynb   # fusion row
```

`run_experiments.py` trains the random baseline, Random Forest, Model A (base
and mixup) and Model B, tests them all with `FinalProject/evaluate.py`, and
writes `results/results.json`, the checkpoints and `outputs/history_*.json`.
Model A takes about 6 minutes per run and Model B about 40 minutes on an RTX
3070. Use `--models pose,video` to run only some rows. Training saves a
checkpoint every epoch, so an interrupted run continues where it stopped.

Overfitting ablation and report figures:

```bash
uv run python scripts/ablate_overfitting.py      # 6 recipes x 3 seeds (~2 h)
uv run python scripts/make_report_figures.py     # report/figures/*.png
```

The same steps can also be run one at a time in the notebooks: `00_data`,
`01_model_a`, `02_model_b`, `03_evaluation`, `04_improvements`.

### Seeds and configuration

- The seed is `SEED = 42` in `FinalProject/config.py`. It is used for the
  player split, weight init, shuffling and augmentation, and is saved in
  `results/results.json`. The ablation uses seeds 42, 43 and 44.
- Every hyperparameter (sequence length, frame count, learning rates, epochs,
  patience, dropout, mixup alpha, augmentation ranges) is in `config.py`.
- The split is saved to `data/splits/player_split_seed42.json`.

## 4. Use the trained checkpoints without training

```python
import torch
from FinalProject import config
from FinalProject.models import bilstm, r2plus1d

model_a = bilstm.PoseBiLSTM()
model_a.load_state_dict(torch.load(config.CHECKPOINT_DIR / "pose.pt", map_location="cpu"))

model_b = r2plus1d.build_r2plus1d(pretrained=False)
model_b.load_state_dict(torch.load(config.CHECKPOINT_DIR / "video.pt", map_location="cpu"))
```

`03_evaluation.ipynb` and `04_improvements.ipynb` load these files, so they run
without retraining (they still need the dataset and pose cache from steps 2-3).

## 5. Tests

```bash
uv run --with pytest python -m pytest tests -q
```

The 40 tests use synthetic data, so they run without the dataset or a GPU.
They cover the manifest and split, pose and video preprocessing, the
DataLoaders, the metrics, the training loop and both models.

## Acknowledgements

- **Dataset:** THETIS. S. Gourgari, G. Goudelis, K. Karpouzis and S. Kollias,
  "THETIS: Three Dimensional Tennis Shots, a Human Action Dataset," CVPR
  Workshops, 2013. <https://github.com/THETIS-dataset/dataset>
- **Pose estimation:** Google MediaPipe Pose Landmarker (lite model).
- **Pretrained model:** torchvision R(2+1)D-18 with Kinetics-400 weights.
  D. Tran et al., "A Closer Look at Spatiotemporal Convolutions for Action
  Recognition," CVPR, 2018.
- **Methods:** mixup (H. Zhang et al., ICLR 2018) and label smoothing
  (C. Szegedy et al., CVPR 2016), both used in the ablation.
- **Libraries:** PyTorch, torchvision, MediaPipe, OpenCV, NumPy, scikit-learn,
  matplotlib, Jupyter, uv.
- **AI tool use:** AI was used to make parts of the code scaffolding and help with error messages, help with documentation inclduing this README
  and pdf report structure was drafted with the assistance of an AI coding assistant (Claude); all outputs were reviewed, run and verified by the authors.
