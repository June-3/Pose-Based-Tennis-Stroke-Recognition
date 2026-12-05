"""Serve cached features to the models as batched PyTorch DataLoaders.

This is the hand-off point between the data pipeline and the models.  The
manifest, player split and per-clip feature cache are turned into one
``DataLoader`` per split that yields ready-to-train tensors:

* Model A (pose)  -> ``(batch, seq_len, 99)`` float, ``(batch,)`` long labels.
* Model B (video) -> ``(batch, 3, num_frames, H, W)`` float, ``(batch,)`` long.

A model author only has to satisfy the matching ``forward``:
``model(x) -> (batch, 12)`` logits.  Augmentation is applied on the train split
only (never a horizontal flip, which would turn a forehand into a backhand).

``records_for_split``, :func:`pose_example` and :func:`video_example` are plain
functions (numpy only, no torch) so the serving logic is unit-testable; the
``Dataset`` classes are thin torch wrappers around them.  This module imports
torch at the top, so it is only loaded when you actually train.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from FinalProject import config
from FinalProject.data import pose_features, splits as splits_mod, thetis, video_clips


def records_for_split(records, assignment, split):
    """Keep only the clips whose player belongs to one split.

    args:
        records: clips from ``thetis.read_manifest``
        assignment: a ``splits.SplitAssignment``
        split: one of ``"train"``, ``"val"``, ``"test"``
    outputs:
        the subset of ``records`` for that split, in their original order
    """
    players = set(assignment.players[split])
    return [record for record in records if record.player in players]


def pose_example(record, cache_root=config.CACHE_DIR, seq_len=config.POSE.seq_len, augment=None, rng=None, features=None):
    """Build one Model A training example from a cached pose sequence.

    args:
        record: a ``thetis.ClipRecord``
        cache_root: root of the feature cache (holds ``pose/<clip_id>.npz``)
        seq_len: fixed sequence length the model expects
        augment: an ``AugmentConfig`` to apply (train only), or ``None``
        rng: a ``numpy.random.Generator`` for the augmentation
        features: already-loaded ``(T, 99)`` array to reuse (skips the ``npz``
            read); pass this when the dataset keeps the cache in memory
    outputs:
        ``(features, label)`` where ``features`` is ``(seq_len, 99)`` float32 and
        ``label`` is an int in ``0..11``
    """
    if features is None:
        features = pose_features.load_sequence(pose_features.cache_path(record.clip_id, cache_root)).features
    if augment is not None:
        features = pose_features.augment_sequence(features, rng if rng is not None else np.random.default_rng(), augment)
    fixed = pose_features.resample_sequence(features, seq_len)
    return fixed.astype(np.float32), int(record.label)


def video_example(record, root=config.THETIS_ROOT, num_frames=config.VIDEO.num_frames, size=config.VIDEO.frame_size, augment=None, rng=None):
    """Build one Model B training example by decoding the clip on the fly.

    args:
        record: a ``thetis.ClipRecord``
        root: the THETIS dataset root (parent of ``VIDEO_RGB/``)
        num_frames: frames to sample
        size: square frame size
        augment: an ``AugmentConfig`` to apply (train only), or ``None``
        rng: a ``numpy.random.Generator`` for the augmentation
    outputs:
        ``(clip, label)`` where ``clip`` is ``(3, num_frames, size, size)`` float32
        and ``label`` is an int in ``0..11``
    """
    span, offset, angle = 1.0, 0.0, 0.0
    if augment is not None:
        rng = rng if rng is not None else np.random.default_rng()
        stretch = rng.uniform(augment.time_stretch_min, augment.time_stretch_max)
        span = min(1.0, 1.0 / stretch)
        offset = rng.uniform(0.0, 1.0)
        angle = rng.uniform(-augment.max_rotation_degrees, augment.max_rotation_degrees)

    clip = video_clips.sample_clip(record.absolute_path(root), num_frames=num_frames, size=size, span=span, offset=offset)
    if angle:
        rotated = np.clip(np.rint(video_clips.rotate_frames(clip.frames, angle)), 0, 255).astype(np.uint8)
        clip = video_clips.VideoClip(frames=rotated, source_frames=clip.source_frames, span=clip.span)
    return clip.to_input().astype(np.float32), int(record.label)


class PoseDataset(Dataset):
    """Model A dataset: cached pose sequences resampled to a fixed length."""

    def __init__(self, records, cache_root=config.CACHE_DIR, seq_len=config.POSE.seq_len, augment=None, seed=config.SEED, preload=False):
        self.records = list(records)
        self.cache_root = cache_root
        self.seq_len = seq_len
        self.augment = augment
        self._rng = np.random.default_rng(seed)
        # The whole pose cache for one split is only ~40-90 MB of float32, so
        # keeping it in RAM removes the per-sample npz decompress (and the
        # DataLoader worker round-trip) that otherwise leaves the GPU idle.
        self._features = (
            [
                pose_features.load_sequence(pose_features.cache_path(record.clip_id, cache_root)).features
                for record in self.records
            ]
            if preload
            else None
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        cached = self._features[index] if self._features is not None else None
        features, label = pose_example(
            self.records[index], self.cache_root, self.seq_len, self.augment, self._rng, features=cached
        )
        return torch.from_numpy(features), label


class VideoDataset(Dataset):
    """Model B dataset: 16 RGB frames decoded from each clip on the fly."""

    def __init__(self, records, root=config.THETIS_ROOT, num_frames=config.VIDEO.num_frames, size=config.VIDEO.frame_size, augment=None, seed=config.SEED):
        self.records = list(records)
        self.root = root
        self.num_frames = num_frames
        self.size = size
        self.augment = augment
        self._rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        clip, label = video_example(self.records[index], self.root, self.num_frames, self.size, self.augment, self._rng)
        return torch.from_numpy(clip), label


def _loaders(dataset_factory, batch_size, num_workers, persistent="all"):
    """Build train/val/test loaders from a ``split -> Dataset`` factory.

    ``persistent_workers`` and ``prefetch_factor`` are only legal when
    ``num_workers > 0``.

    ``persistent`` says which splits keep their workers alive:

    * ``"all"`` - every split. Right for pose features: the cache is small, and
      respawning 4 Windows workers on every epoch costs more than an epoch of
      GPU work, which shows up as sawtooth utilisation.
    * ``"train"`` - only the train split. Right for video: three long-lived
      pools of 8 decoders is what triggered the ``DataLoader worker ...
      exited unexpectedly`` / ``MemoryError`` crash.
    """
    loaders = {}
    for name in splits_mod.SPLIT_NAMES:
        kwargs = {
            "num_workers": num_workers,
            "pin_memory": torch.cuda.is_available(),
            "drop_last": False,
        }
        if num_workers > 0:
            kwargs["prefetch_factor"] = 2
            kwargs["persistent_workers"] = (name == "train") if persistent == "train" else True
        loaders[name] = DataLoader(
            dataset_factory(name),
            batch_size=batch_size,
            shuffle=(name == "train"),
            **kwargs,
        )
    return loaders


def _load_manifest_and_split(manifest_path, split_path):
    records = thetis.read_manifest(manifest_path)
    assignment = splits_mod.load_splits(split_path)
    return records, assignment


def get_pose_loaders(
    manifest_path=config.DATA_ROOT / "manifest.csv",
    split_path=config.SPLIT_DIR / f"player_split_seed{config.SEED}.json",
    cache_root=config.CACHE_DIR,
    batch_size=config.POSE_TRAIN.batch_size,
    augment=config.AUGMENT,
    num_workers=0,
    seed=config.SEED,
    preload=False,
):
    """Build the Model A ``{train, val, test}`` DataLoaders.

    args:
        manifest_path: the clip manifest CSV
        split_path: the player-split JSON
        cache_root: root of the pose feature cache
        batch_size: examples per batch
        augment: augmentation for the train split (``None`` disables it)
        num_workers: DataLoader worker processes
        seed: base seed for augmentation
        preload: read every cached sequence into RAM when the dataset is built
    outputs:
        a dict mapping each split name to a ``DataLoader`` of
        ``((batch, seq_len, 99) float, (batch,) long)`` batches
    """
    records, assignment = _load_manifest_and_split(manifest_path, split_path)

    def factory(name):
        return PoseDataset(
            records_for_split(records, assignment, name),
            cache_root=cache_root,
            seq_len=config.POSE.seq_len,
            augment=augment if name == "train" else None,
            seed=seed,
            preload=preload,
        )

    return _loaders(factory, batch_size, num_workers, persistent="all")


def get_video_loaders(
    manifest_path=config.DATA_ROOT / "manifest.csv",
    split_path=config.SPLIT_DIR / f"player_split_seed{config.SEED}.json",
    root=config.THETIS_ROOT,
    batch_size=config.VIDEO_TRAIN.batch_size,
    augment=config.AUGMENT,
    num_workers=0,
    seed=config.SEED,
):
    """Build the Model B ``{train, val, test}`` DataLoaders.

    args:
        manifest_path: the clip manifest CSV
        split_path: the player-split JSON
        root: the THETIS dataset root (clips are decoded on the fly)
        batch_size: examples per batch
        augment: augmentation for the train split (``None`` disables it)
        num_workers: DataLoader worker processes
        seed: base seed for augmentation
    outputs:
        a dict mapping each split name to a ``DataLoader`` of
        ``((batch, 3, num_frames, H, W) float, (batch,) long)`` batches
    """
    records, assignment = _load_manifest_and_split(manifest_path, split_path)

    def factory(name):
        return VideoDataset(
            records_for_split(records, assignment, name),
            root=root,
            num_frames=config.VIDEO.num_frames,
            size=config.VIDEO.frame_size,
            augment=augment if name == "train" else None,
            seed=seed,
        )

    return _loaders(factory, batch_size, num_workers, persistent="train")
