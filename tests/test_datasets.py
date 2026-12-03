"""Smoke test the data -> model hand-off (PoseDataset / DataLoader).

Uses a synthetic pose cache written to a tempdir, so no THETIS download and no
MediaPipe are needed.  The DataLoader part is skipped when torch is absent.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import torch  # noqa: F401

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

SKIP_NUMPY = "numpy is not installed"
SKIP_TORCH = "torch is not installed"


def _fake_records():
    from FinalProject.data.thetis import ClipRecord

    records = []
    # 4 players x 2 classes x 1 take -> 8 clips.
    for player in range(1, 5):
        for class_name in ("backhand", "smash"):
            clip_id = f"p{player}_{class_name}_s1"
            records.append(
                ClipRecord(clip_id=clip_id, player=player, class_name=class_name, rel_path=f"VIDEO_RGB/{class_name}/{clip_id}.avi")
            )
    return records


def _write_cache(records, cache_root):
    from FinalProject.data import pose_features

    for index, record in enumerate(records):
        frames = 40 + index  # varied length, exercises resampling
        sequence = pose_features.PoseSequence(
            features=np.random.default_rng(index).standard_normal((frames, 99)).astype(np.float32),
            valid=np.ones(frames, dtype=bool),
            source_frames=frames,
        )
        pose_features.save_sequence(sequence, record.clip_id, cache_root=cache_root)


def _assignment(records):
    from FinalProject.data import splits

    return splits.assign_players(records, seed=0)


def test_records_for_split_partitions_by_player() -> None:
    from FinalProject.data import datasets, splits

    records = _fake_records()
    assignment = _assignment(records)
    parts = {name: datasets.records_for_split(records, assignment, name) for name in splits.SPLIT_NAMES}

    # Every clip lands in exactly one split, and no player spans two splits.
    assert sum(len(part) for part in parts.values()) == len(records)
    seen_players = {record.player for part in parts.values() for record in part}
    assert seen_players == {record.player for record in records}
    for name in splits.SPLIT_NAMES:
        players = {record.player for record in parts[name]}
        others = {record.player for other in splits.SPLIT_NAMES if other != name for record in parts[other]}
        assert players.isdisjoint(others)


def test_pose_example_shape_label_and_augmentation() -> None:
    from FinalProject import config
    from FinalProject.data import datasets

    records = _fake_records()
    with tempfile.TemporaryDirectory() as tmp:
        _write_cache(records, tmp)

        features, label = datasets.pose_example(records[0], cache_root=tmp, seq_len=config.POSE.seq_len)
        assert features.shape == (config.POSE.seq_len, config.POSE.feature_dim)
        assert features.dtype == np.float32
        assert label == config.CLASS_TO_IDX["backhand"]

        # Augmentation still returns the fixed model shape.
        rng = np.random.default_rng(0)
        aug, _ = datasets.pose_example(records[0], cache_root=tmp, seq_len=config.POSE.seq_len, augment=config.AUGMENT, rng=rng)
        assert aug.shape == (config.POSE.seq_len, config.POSE.feature_dim)
        assert np.all(np.isfinite(aug))


def test_pose_dataloader_yields_model_ready_batches() -> None:
    if not HAVE_TORCH:
        print(f"SKIP: {SKIP_TORCH}")
        return
    import torch
    from torch.utils.data import DataLoader

    from FinalProject import config
    from FinalProject.data import datasets

    records = _fake_records()
    with tempfile.TemporaryDirectory() as tmp:
        _write_cache(records, tmp)
        dataset = datasets.PoseDataset(records, cache_root=tmp, augment=config.AUGMENT)
        loader = DataLoader(dataset, batch_size=4, shuffle=True)

        x, y = next(iter(loader))
        assert tuple(x.shape) == (4, config.POSE.seq_len, config.POSE.feature_dim)
        assert x.dtype == torch.float32
        assert tuple(y.shape) == (4,)
        assert int(y.min()) >= 0 and int(y.max()) <= config.NUM_CLASSES - 1


def _run_all() -> int:
    if np is None:
        print(f"SKIP: {SKIP_NUMPY}")
        return 0
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
