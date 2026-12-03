"""CPU smoke tests for the Model A / Model B input pipelines.

Everything here runs on synthetic arrays: no THETIS download, no MediaPipe, no
GPU. OpenCV is not touched either - the decoding wrappers are exercised only
through their pure-numpy helpers.

Run with ``python tests/test_features.py`` (or pytest) after installing numpy.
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
except ImportError:  # pragma: no cover - depends on environment
    np = None

SKIP_REASON = "numpy is not installed (uv sync --extra cpu)"

POSITION_TOLERANCE = 1e-5


def _landmarks(frames: int = 40, visibility: float = 0.9) -> "np.ndarray":
    """Synthetic 33-landmark clip: hips at y=0.6, shoulders at y=0.4, moving wrist."""
    from FinalProject import config

    landmarks = np.zeros((frames, 33, 4), dtype=np.float32)
    landmarks[:, :, 3] = visibility
    landmarks[:, config.POSE.left_hip] = [0.45, 0.60, 0.0, visibility]
    landmarks[:, config.POSE.right_hip] = [0.55, 0.60, 0.0, visibility]
    landmarks[:, config.POSE.left_shoulder] = [0.47, 0.40, 0.0, visibility]
    landmarks[:, config.POSE.right_shoulder] = [0.53, 0.40, 0.0, visibility]
    time = np.linspace(0.0, 2.0 * np.pi, frames, dtype=np.float32)
    landmarks[:, 16] = np.stack(
        [0.5 + 0.1 * np.sin(time), 0.5 + 0.1 * np.cos(time), np.zeros_like(time), np.full_like(time, visibility)],
        axis=1,
    )
    return landmarks


def _sequence(frames: int = 40) -> "np.ndarray":
    """Synthetic normalised sequence with every feature linear in time."""
    from FinalProject import config

    steps = np.linspace(0.0, 1.0, frames, dtype=np.float32)[:, None]
    return np.repeat(steps, config.POSE.feature_dim, axis=1)


def test_normalize_keypoints_centres_on_hips() -> None:
    from FinalProject import config
    from FinalProject.data import pose_features

    normalized, visibility = pose_features.normalize_keypoints(_landmarks())
    assert normalized.shape == (40, 33, 3)
    assert visibility.shape == (40, 33)

    hip = 0.5 * (normalized[:, config.POSE.left_hip] + normalized[:, config.POSE.right_hip])
    shoulder = 0.5 * (normalized[:, config.POSE.left_shoulder] + normalized[:, config.POSE.right_shoulder])
    assert np.allclose(hip, 0.0, atol=POSITION_TOLERANCE), "the hip midpoint must be the origin"
    assert np.allclose(np.linalg.norm(shoulder - hip, axis=1), 1.0, atol=POSITION_TOLERANCE)


def test_normalize_keypoints_is_scale_and_translation_invariant() -> None:
    from FinalProject.data import pose_features

    base = _landmarks()
    scaled = base.copy()
    scaled[..., :3] = base[..., :3] * 1.7 + 0.3

    normalized_base, _ = pose_features.normalize_keypoints(base)
    normalized_scaled, _ = pose_features.normalize_keypoints(scaled)
    assert np.allclose(normalized_base, normalized_scaled, atol=1e-4)


def test_fill_missing_frames_interpolates_and_flags() -> None:
    from FinalProject.data import pose_features

    sequence = _sequence(frames=30)
    visibility = np.full((30, 33), 0.9, dtype=np.float32)

    sequence[12:15] = np.nan
    visibility[12:15] = 0.0

    from FinalProject.data import pose_features as pf

    filled, valid = pf.fill_missing_frames(sequence, visibility)
    assert valid.sum() == 27
    assert np.all(np.isfinite(filled))
    # The synthetic sequence is linear, so interpolation must be exact.
    assert np.allclose(filled, _sequence(frames=30), atol=1e-5)


def test_fill_missing_frames_rejects_a_clip_without_pose() -> None:
    from FinalProject.data import pose_features

    sequence = np.full((10, 99), np.nan, dtype=np.float32)
    visibility = np.zeros((10, 33), dtype=np.float32)
    try:
        pose_features.fill_missing_frames(sequence, visibility)
    except pose_features.PoseExtractionError:
        return
    raise AssertionError("an all-NaN clip must raise PoseExtractionError")


def test_resample_sequence_keeps_shape_and_monotonic_time() -> None:
    from FinalProject import config
    from FinalProject.data import pose_features

    resampled = pose_features.resample_sequence(_sequence(frames=150), config.POSE.seq_len)
    assert resampled.shape == (config.POSE.seq_len, config.POSE.feature_dim)
    assert np.allclose(resampled[:, 0], np.linspace(0.0, 1.0, config.POSE.seq_len), atol=1e-5)

    same = pose_features.resample_sequence(_sequence(frames=64), 64)
    assert same.shape == (64, config.POSE.feature_dim)


def test_rotate_sequence_rotates_in_the_image_plane() -> None:
    from FinalProject import config
    from FinalProject.data import pose_features

    sequence = np.zeros((2, config.POSE.feature_dim), dtype=np.float32)
    points = sequence.reshape(2, config.POSE.num_keypoints, config.POSE.coords_per_keypoint)
    points[:, 0, :3] = [1.0, 0.0, 0.5]

    rotated = pose_features.rotate_sequence(sequence, 90.0)
    rotated_points = rotated.reshape(2, config.POSE.num_keypoints, config.POSE.coords_per_keypoint)
    assert np.allclose(rotated_points[:, 0, 0], 0.0, atol=1e-5)
    assert np.allclose(rotated_points[:, 0, 1], 1.0, atol=1e-5)
    assert np.allclose(rotated_points[:, 0, 2], 0.5, atol=1e-5), "depth must not be rotated"


def test_crop_span_uses_offset_fraction() -> None:
    from FinalProject.data import pose_features

    sequence = _sequence(frames=100)
    start = pose_features.crop_span(sequence, span=0.5, offset=0.0)
    middle = pose_features.crop_span(sequence, span=0.5, offset=1.0)
    assert start.shape[0] == 50 and middle.shape[0] == 50
    assert np.isclose(start[0, 0], 0.0)
    assert np.isclose(middle[0, 0], 50 / 99, atol=1e-6)


def test_augment_sequence_stays_inside_the_config() -> None:
    from FinalProject import config
    from FinalProject.data import pose_features

    rng = np.random.default_rng(config.SEED)
    sequence = _sequence(frames=64)
    for _ in range(5):
        augmented = pose_features.augment_sequence(sequence, rng)
        assert augmented.shape[1] == config.POSE.feature_dim
        assert 50 <= augmented.shape[0] <= 64, "cropping must stay between 1/1.15 and the full clip"
        assert np.all(np.isfinite(augmented))

    # With augmentation disabled the sequence must come back untouched.
    identity = config.AugmentConfig(max_rotation_degrees=0.0, time_stretch_min=1.0, time_stretch_max=1.0)
    assert np.allclose(pose_features.augment_sequence(sequence, rng, identity), sequence)


def test_uniform_frame_indices_cover_the_clip() -> None:
    from FinalProject.data import video_clips

    indices = video_clips.uniform_frame_indices(total_frames=200, num_frames=16, span=1.0)
    assert indices.shape == (16,)
    assert indices[0] == 0 and indices[-1] == 199
    assert np.all(np.diff(indices) > 0)

    cropped = video_clips.uniform_frame_indices(total_frames=200, num_frames=16, span=0.85, offset=1.0)
    assert cropped[0] == 30 and cropped[-1] == 199, "offset=1 anchors the window at the end of the clip"

    short = video_clips.uniform_frame_indices(total_frames=10, num_frames=16)
    assert short.shape == (16,), "short clips are padded by repeating frames"
    assert short.min() >= 0 and short.max() <= 9


def test_resize_frames_handles_constants_and_shape() -> None:
    from FinalProject.data import video_clips

    frames = np.full((3, 40, 60, 3), 100.0, dtype=np.float32)
    resized = video_clips.resize_frames(frames, size=32)
    assert resized.shape == (3, 32, 32, 3)
    assert np.allclose(resized, 100.0, atol=1e-3)

    gradient = np.tile(np.linspace(0, 255, 60, dtype=np.float32), (2, 40, 1))[..., None].repeat(3, axis=-1)
    down = video_clips.resize_frames(gradient, size=30)
    assert down[0, 0, 0, 0] < down[0, 0, -1, 0], "the gradient must survive the resize"


def test_rotate_frames_keeps_constant_images_constant() -> None:
    from FinalProject.data import video_clips

    frames = np.full((2, 16, 16, 3), 128.0, dtype=np.float32)
    assert np.allclose(video_clips.rotate_frames(frames, 0.0), frames)
    rotated = video_clips.rotate_frames(frames, 90.0)
    assert rotated.shape == frames.shape
    assert np.allclose(rotated, 128.0, atol=1e-3), "border clamping prevents black corners"


def test_normalize_frames_matches_the_kinetics_statistics() -> None:
    from FinalProject import config
    from FinalProject.data import video_clips

    frames = np.full((2, 8, 8, 3), 128, dtype=np.uint8)
    normalized = video_clips.normalize_frames(frames)
    assert normalized.shape == (2, 3, 8, 8)
    assert normalized.dtype == np.float32

    expected = (128 / 255.0 - np.asarray(config.VIDEO.mean)) / np.asarray(config.VIDEO.std)
    assert np.allclose(normalized[:, :, 0, 0], expected[None, :], atol=1e-5)

    clip = video_clips.VideoClip(frames=frames, source_frames=10)
    assert clip.to_input().shape == (3, 2, 8, 8)


def test_pose_cache_round_trip() -> None:
    from FinalProject.data import pose_features

    sequence = pose_features.PoseSequence(
        features=_sequence(frames=50), valid=np.ones(50, dtype=bool), source_frames=50
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = pose_features.save_sequence(sequence, "p01_backhand_1", cache_root=tmp)
        assert path.exists()
        loaded = pose_features.load_sequence(path)
        assert np.allclose(loaded.features, sequence.features)
        assert loaded.valid.all()
        assert loaded.source_frames == 50
        assert np.allclose(loaded.to_fixed(64), pose_features.resample_sequence(sequence.features, 64))


def test_video_cache_round_trip() -> None:
    from FinalProject.data import video_clips

    clip = video_clips.VideoClip(frames=np.zeros((16, 8, 8, 3), dtype=np.uint8), source_frames=42, span=0.9)
    with tempfile.TemporaryDirectory() as tmp:
        path = video_clips.save_clip(clip, "p01_backhand_1", cache_root=tmp)
        loaded = video_clips.load_clip(path)
        assert loaded.frames.shape == (16, 8, 8, 3)
        assert loaded.source_frames == 42
        assert np.isclose(loaded.span, 0.9)


def test_summarize_quality_flags_low_detection_and_failures() -> None:
    from FinalProject.data import quality

    entries = [
        {"clip_id": "p01_smash_1", "class_name": "smash", "status": "ok", "frames": 40, "detection_rate": 0.95, "error": None},
        {"clip_id": "p02_smash_1", "class_name": "smash", "status": "ok", "frames": 30, "detection_rate": 0.30, "error": None},
        {"clip_id": "p03_backhand_1", "class_name": "backhand", "status": "failed", "frames": 0, "detection_rate": 0.0, "error": "PoseExtractionError: no pose"},
    ]
    report = quality.summarize_quality(entries, min_detection_rate=0.5)

    assert (report["num_clips"], report["num_ok"], report["num_failed"]) == (3, 2, 1)
    assert np.isclose(report["overall_mean_detection_rate"], 0.625)
    assert report["per_class"]["smash"]["clips"] == 2
    assert np.isclose(report["per_class"]["smash"]["min_detection_rate"], 0.30)
    # Only the 30%-detection clip is flagged; the failure is listed separately.
    assert [item["clip_id"] for item in report["low_detection"]] == ["p02_smash_1"]
    assert [item["clip_id"] for item in report["failures"]] == ["p03_backhand_1"]
    assert isinstance(quality.format_report(report), str)


def _run_all() -> int:
    if np is None:
        print(f"SKIP: {SKIP_REASON}")
        return 0
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
