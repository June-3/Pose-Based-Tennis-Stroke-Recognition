"""Project settings: paths, class names, split ratios, seed and hyperparameters.

Only uses the standard library, and every path is built from PROJECT_ROOT so
nothing is hard-coded.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Dataset and cached features (not in the repo).
DATA_ROOT: Path = PROJECT_ROOT / "data"

# data/THETIS/VIDEO_RGB/<class>/<player>_<action>_<take>.avi
THETIS_ROOT: Path = DATA_ROOT / "THETIS"

THETIS_RGB_DIRNAME: str = "VIDEO_RGB"

CACHE_DIR: Path = DATA_ROOT / "cache"

SPLIT_DIR: Path = DATA_ROOT / "splits"

OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"

CHECKPOINT_DIR: Path = PROJECT_ROOT / "FinalProject" / "checkpoints"

# Label of a class = its index here.
CLASS_NAMES: tuple[str, ...] = (
    "backhand",
    "backhand2hands",
    "backhand_slice",
    "backhand_volley",
    "flat_service",
    "forehand_flat",
    "forehand_openstands",
    "forehand_slice",
    "forehand_volley",
    "kick_service",
    "slice_service",
    "smash",
)

NUM_CLASSES: int = len(CLASS_NAMES)

CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}

# Short names used in THETIS file names, mapped to the folder names.
CLASS_ALIASES: dict[str, str] = {
    "backhand": "backhand",
    "backhand2h": "backhand2hands",
    "backhand2hands": "backhand2hands",
    "backhand_slice": "backhand_slice",
    "bslice": "backhand_slice",
    "backhand_volley": "backhand_volley",
    "bvolley": "backhand_volley",
    "flat_service": "flat_service",
    "serflat": "flat_service",
    "forehand_flat": "forehand_flat",
    "foreflat": "forehand_flat",
    "forehand_openstands": "forehand_openstands",
    "foreopen": "forehand_openstands",
    "forehand_slice": "forehand_slice",
    "fslice": "forehand_slice",
    "forehand_volley": "forehand_volley",
    "fvolley": "forehand_volley",
    "kick_service": "kick_service",
    "serkick": "kick_service",
    "slice_service": "slice_service",
    "serslice": "slice_service",
    "smash": "smash",
}

NUM_PLAYERS: int = 55

# 55 players x 12 classes x 3 takes
EXPECTED_NUM_CLIPS: int = 1980

EXPECTED_CLIPS_PER_CLASS: int = EXPECTED_NUM_CLIPS // NUM_CLASSES  # 165

# Used for the split, weight init, shuffling and augmentation.
SEED: int = 42


@dataclass(frozen=True)
class SplitConfig:
    """Player-level split of the 55 THETIS subjects."""

    train: float = 0.70
    val: float = 0.15
    test: float = 0.15
    seed: int = SEED

    def as_dict(self) -> dict[str, float]:
        return {"train": self.train, "val": self.val, "test": self.test}


@dataclass(frozen=True)
class PoseConfig:
    """Model A: MediaPipe keypoints resampled to a fixed-length sequence."""

    seq_len: int = 64
    num_keypoints: int = 33
    # x, y, z per landmark
    coords_per_keypoint: int = 3
    # MediaPipe landmark indices for normalisation
    left_hip: int = 23
    right_hip: int = 24
    left_shoulder: int = 11
    right_shoulder: int = 12

    @property
    def feature_dim(self) -> int:
        """Flattened feature width of one frame (33 * 3 = 99)."""
        return self.num_keypoints * self.coords_per_keypoint


@dataclass(frozen=True)
class VideoConfig:
    """Model B: uniformly sampled RGB clips for R(2+1)D-18."""

    num_frames: int = 16
    frame_size: int = 112
    # Kinetics-400 mean/std
    mean: tuple[float, float, float] = (0.43216, 0.394666, 0.37645)
    std: tuple[float, float, float] = (0.22803, 0.22145, 0.216989)


@dataclass(frozen=True)
class AugmentConfig:
    """Motion-aware augmentation.

    No horizontal flip, since a flipped forehand looks like a backhand.
    """

    max_rotation_degrees: float = 10.0
    time_stretch_min: float = 0.85
    time_stretch_max: float = 1.15
    allow_horizontal_flip: bool = False
    # Pose only, off by default (used in the ablation)
    jitter_std: float = 0.0
    scale_min: float = 1.0
    scale_max: float = 1.0


@dataclass(frozen=True)
class PoseTrainConfig:
    """Training recipe for the 2-layer BiLSTM (Model A)."""

    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.3
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 60
    patience: int = 10
    # Chosen by scripts/ablate_overfitting.py
    mixup_alpha: float = 0.2


@dataclass(frozen=True)
class VideoTrainConfig:
    """Two-stage fine-tuning recipe for R(2+1)D-18 (Model B)."""

    batch_size: int = 8
    head_epochs: int = 8
    head_learning_rate: float = 1e-3
    finetune_epochs: int = 12
    finetune_learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    patience: int = 5


@dataclass(frozen=True)
class Paths:
    """All project directories in one place."""

    project_root: Path = PROJECT_ROOT
    data_root: Path = DATA_ROOT
    thetis_root: Path = THETIS_ROOT
    cache_dir: Path = CACHE_DIR
    split_dir: Path = SPLIT_DIR
    output_dir: Path = OUTPUT_DIR
    checkpoint_dir: Path = CHECKPOINT_DIR

    @property
    def thetis_rgb_dir(self) -> Path:
        return self.thetis_root / THETIS_RGB_DIRNAME

    def ensure(self) -> "Paths":
        """Create the generated directories (not the dataset itself)."""
        for directory in (self.cache_dir, self.split_dir, self.output_dir, self.checkpoint_dir):
            directory.mkdir(parents=True, exist_ok=True)
        return self


PATHS = Paths()

SPLIT = SplitConfig()
POSE = PoseConfig()
VIDEO = VideoConfig()
AUGMENT = AugmentConfig()
POSE_TRAIN = PoseTrainConfig()
VIDEO_TRAIN = VideoTrainConfig()

# Saved alongside results.
RUN_METADATA: dict[str, object] = {
    "seed": SEED,
    "num_classes": NUM_CLASSES,
    "class_names": list(CLASS_NAMES),
    "split": SPLIT.as_dict(),
}
