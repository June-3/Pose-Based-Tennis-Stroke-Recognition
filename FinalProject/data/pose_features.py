"""Model A input pipeline: MediaPipe pose keypoints to a normalised sequence.

Each frame's 33 landmarks are centred on the hip midpoint and scaled by the
shoulder-hip distance, so the representation is invariant to where the player
stands and how large they appear.  Missing detections are linearly interpolated,
the variable-length clip is resampled to a fixed 64x99 sequence at training
time, and motion-aware augmentation (small rotations and time-stretch crops, but
never a horizontal flip) is applied.  The numeric helpers are pure numpy and
unit-tested; only :class:`PoseExtractor` needs MediaPipe and OpenCV.
"""

from pathlib import Path

import numpy as np

from FinalProject import config


class PoseExtractionError(RuntimeError):
    """Raised when a clip yields no usable pose (e.g. the player is never found)."""


def normalize_keypoints(landmarks):
    """Hip-centre and torso-scale a landmark clip.

    args:
        landmarks: float array of shape ``(T, 33, 4)`` with ``(x, y, z,
            visibility)`` per landmark
    outputs:
        a ``(normalized, visibility)`` pair where ``normalized`` has shape
        ``(T, 33, 3)`` (hip midpoint at the origin, shoulder-hip distance = 1)
        and ``visibility`` has shape ``(T, 33)``
    """
    landmarks = np.asarray(landmarks, dtype=np.float32)
    xyz = landmarks[..., :3]
    visibility = landmarks[..., 3]

    hip = 0.5 * (xyz[:, config.POSE.left_hip] + xyz[:, config.POSE.right_hip])
    shoulder = 0.5 * (xyz[:, config.POSE.left_shoulder] + xyz[:, config.POSE.right_shoulder])
    scale = np.linalg.norm(shoulder - hip, axis=1)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)

    normalized = (xyz - hip[:, None, :]) / scale[:, None, None]
    return normalized.astype(np.float32), visibility.astype(np.float32)


def fill_missing_frames(sequence, visibility):
    """Interpolate frames with no detection and flag which frames were real.

    args:
        sequence: float array of shape ``(T, feature_dim)``; undetected frames
            may be NaN
        visibility: float array of shape ``(T, 33)``; a frame counts as missing
            when none of its landmarks are visible
    outputs:
        a ``(filled, valid)`` pair: ``filled`` is finite with shape
        ``(T, feature_dim)`` and ``valid`` is a bool array of shape ``(T,)``
    raises:
        PoseExtractionError: if no frame has a visible pose
    """
    sequence = np.asarray(sequence, dtype=np.float32).copy()
    visibility = np.asarray(visibility, dtype=np.float32)

    valid = visibility.max(axis=1) > 0.0
    if not valid.any():
        raise PoseExtractionError("no frame in the clip has a visible pose")

    frames = np.arange(sequence.shape[0])
    good = frames[valid]
    for column in range(sequence.shape[1]):
        sequence[:, column] = np.interp(frames, good, sequence[good, column])
    return sequence.astype(np.float32), valid


def resample_sequence(sequence, seq_len=config.POSE.seq_len):
    """Linearly resample a sequence to a fixed number of frames.

    args:
        sequence: float array of shape ``(T, feature_dim)``
        seq_len: target number of frames
    outputs:
        a float32 array of shape ``(seq_len, feature_dim)``
    """
    sequence = np.asarray(sequence, dtype=np.float32)
    source = sequence.shape[0]
    if source == seq_len:
        return sequence.astype(np.float32)
    old_t = np.linspace(0.0, 1.0, source)
    new_t = np.linspace(0.0, 1.0, seq_len)
    resampled = np.empty((seq_len, sequence.shape[1]), dtype=np.float32)
    for column in range(sequence.shape[1]):
        resampled[:, column] = np.interp(new_t, old_t, sequence[:, column])
    return resampled


def rotate_sequence(sequence, degrees):
    """Rotate the x/y of every landmark in the image plane (depth untouched).

    args:
        sequence: float array of shape ``(T, feature_dim)`` (feature_dim = 33*3)
        degrees: counter-clockwise rotation angle
    outputs:
        a float32 array of the same shape
    """
    sequence = np.asarray(sequence, dtype=np.float32)
    points = sequence.reshape(sequence.shape[0], config.POSE.num_keypoints, config.POSE.coords_per_keypoint)
    theta = np.deg2rad(degrees)
    cos, sin = np.cos(theta), np.sin(theta)
    x, y = points[..., 0], points[..., 1]
    rotated = points.copy()
    rotated[..., 0] = cos * x - sin * y
    rotated[..., 1] = sin * x + cos * y
    return rotated.reshape(sequence.shape).astype(np.float32)


def crop_span(sequence, span, offset=0.0):
    """Keep a contiguous temporal window of the sequence.

    args:
        sequence: float array of shape ``(T, feature_dim)``
        span: fraction of the clip to keep, in (0, 1]
        offset: window position, 0 = start, 1 = end
    outputs:
        a float32 array of shape ``(round(span*T), feature_dim)``
    """
    sequence = np.asarray(sequence, dtype=np.float32)
    total = sequence.shape[0]
    length = max(int(round(span * total)), 1)
    length = min(length, total)
    start = int(round(offset * (total - length)))
    return sequence[start : start + length]


def augment_sequence(sequence, rng, augment=config.AUGMENT):
    """Apply motion-aware augmentation (time-stretch crop + small rotation,
    plus optional whole-body scaling and keypoint jitter).

    args:
        sequence: float array of shape ``(T, feature_dim)``
        rng: a ``numpy.random.Generator``
        augment: an :class:`~FinalProject.config.AugmentConfig`
    outputs:
        an augmented float32 array; horizontal flips are never applied (a
        flipped forehand is a backhand)
    """
    stretch = rng.uniform(augment.time_stretch_min, augment.time_stretch_max)
    span = min(1.0, 1.0 / stretch)
    offset = rng.uniform(0.0, 1.0)
    cropped = crop_span(sequence, span, offset)

    angle = rng.uniform(-augment.max_rotation_degrees, augment.max_rotation_degrees)
    out = rotate_sequence(cropped, angle)
    # Optional extras; skipped entirely at their defaults so the base recipe's
    # random stream is unchanged.
    if augment.scale_min != 1.0 or augment.scale_max != 1.0:
        out = out * np.float32(rng.uniform(augment.scale_min, augment.scale_max))
    if augment.jitter_std > 0:
        out = out + rng.normal(0.0, augment.jitter_std, out.shape).astype(np.float32)
    return out.astype(np.float32)


class PoseSequence:
    """A hip-normalised landmark sequence plus its per-frame detection mask."""

    def __init__(self, features, valid, source_frames):
        self.features = np.asarray(features, dtype=np.float32)
        self.valid = np.asarray(valid, dtype=bool)
        self.source_frames = int(source_frames)

    @property
    def num_frames(self):
        """Number of stored (variable-length) frames."""
        return self.features.shape[0]

    def to_fixed(self, seq_len=config.POSE.seq_len):
        """Resample the stored features to a fixed ``seq_len`` sequence."""
        return resample_sequence(self.features, seq_len)


def cache_path(clip_id, cache_root=config.CACHE_DIR):
    """Return the ``.npz`` cache path for a clip's pose features."""
    return Path(cache_root) / "pose" / f"{clip_id}.npz"


def save_sequence(sequence, clip_id, cache_root=config.CACHE_DIR):
    """Save a :class:`PoseSequence` to the feature cache.

    args:
        sequence: a :class:`PoseSequence`
        clip_id: the clip id (used as the file stem)
        cache_root: root of the feature cache
    outputs:
        the ``Path`` the sequence was written to
    """
    path = cache_path(clip_id, cache_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, features=sequence.features, valid=sequence.valid, source_frames=sequence.source_frames
    )
    return path


def load_sequence(path):
    """Load a :class:`PoseSequence` written by :func:`save_sequence`."""
    with np.load(path) as data:
        return PoseSequence(
            features=data["features"], valid=data["valid"], source_frames=int(data["source_frames"])
        )


#: MediaPipe Pose Landmarker (lite) model asset, and where it is cached locally.
_POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
_POSE_MODEL_PATH = config.DATA_ROOT / "mediapipe" / "pose_landmarker_lite.task"


def ensure_pose_model(path=_POSE_MODEL_PATH, url=_POSE_MODEL_URL):
    """Download the Pose Landmarker model asset once and return its path.

    args:
        path: where to cache the ``.task`` model (git-ignored under ``data/``)
        url: the model asset URL
    outputs:
        the local ``Path`` to the model file
    """
    import urllib.request

    path = Path(path)
    if not path.exists() or path.stat().st_size < 1000:
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


class PoseExtractor:
    """Wraps a MediaPipe Pose Landmarker so one graph is reused across clips.

    Uses MediaPipe's current Tasks API (the legacy ``mp.solutions.pose`` graph
    was removed in newer releases).  MediaPipe and OpenCV are imported lazily, so
    importing this module (and the pure-numpy helpers above) stays cheap and
    dependency-free for the tests.
    """

    def __init__(self, model_path=None, min_detection_confidence=0.5):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        model_path = ensure_pose_model() if model_path is None else Path(model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def landmarks_for_frames(self, frames):
        """Run pose estimation over RGB frames into a ``(T, 33, 4)`` array.

        args:
            frames: uint8 array of shape ``(T, H, W, 3)`` in RGB order
        outputs:
            a float32 array of shape ``(T, 33, 4)``; frames with no detection
            are filled with NaN coordinates and zero visibility
        """
        import mediapipe as mp

        output = np.full((len(frames), config.POSE.num_keypoints, 4), np.nan, dtype=np.float32)
        for index, frame in enumerate(frames):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
            result = self._landmarker.detect(image)
            if not result.pose_landmarks:
                output[index, :, 3] = 0.0
                continue
            for landmark_index, landmark in enumerate(result.pose_landmarks[0]):
                output[index, landmark_index] = (landmark.x, landmark.y, landmark.z, landmark.visibility)
        return output

    def close(self):
        """Release the underlying MediaPipe graph."""
        self._landmarker.close()


def extract_sequence(video_path, extractor):
    """Decode a clip and turn it into a normalised :class:`PoseSequence`.

    args:
        video_path: path to an ``.avi`` clip
        extractor: a :class:`PoseExtractor`
    outputs:
        a variable-length :class:`PoseSequence` (resample with ``to_fixed`` at
        training time)
    raises:
        PoseExtractionError: if the clip yields no usable pose
    """
    from FinalProject.data import video_io

    frames = video_io.read_frames(video_path)  # (T, H, W, 3) uint8, RGB
    landmarks = extractor.landmarks_for_frames(frames)
    normalized, visibility = normalize_keypoints(landmarks)
    flat = normalized.reshape(normalized.shape[0], config.POSE.feature_dim)
    filled, valid = fill_missing_frames(flat, visibility)
    return PoseSequence(features=filled, valid=valid, source_frames=len(frames))
