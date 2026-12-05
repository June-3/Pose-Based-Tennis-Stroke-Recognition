"""Model B input pipeline: sample 16 RGB frames per clip for R(2+1)D-18.

A clip is reduced to a fixed number of uniformly spaced frames (optionally over
a cropped temporal window, for time-stretch augmentation), resized to a square,
and normalised with the Kinetics-400 statistics the pretrained backbone expects.
The frame-index maths, resize, rotation and normalisation are pure numpy so they
can be unit-tested without OpenCV; only :func:`sample_clip` touches the decoder.
"""

import numpy as np

from FinalProject import config


def uniform_frame_indices(total_frames, num_frames=config.VIDEO.num_frames, span=1.0, offset=0.0):
    """Pick ``num_frames`` evenly spaced frame indices from a (cropped) clip.

    args:
        total_frames: number of frames in the source clip
        num_frames: how many indices to return
        span: fraction of the clip to sample from (``<1`` crops it)
        offset: where the cropped window sits, 0 = start, 1 = end
    outputs:
        an int array of shape ``(num_frames,)`` with values in
        ``[0, total_frames - 1]``; short clips are padded by repeating frames
    """
    total_frames = max(int(total_frames), 1)
    window = max(int(round(span * total_frames)), 1)
    window = min(window, total_frames)
    start = int(round(offset * (total_frames - window)))
    end = start + window - 1
    indices = np.rint(np.linspace(start, end, num_frames)).astype(np.int64)
    return np.clip(indices, 0, total_frames - 1)


def resize_frames(frames, size=config.VIDEO.frame_size):
    """Bilinearly resize a stack of frames to ``size x size`` (pure numpy).

    Each frame is resized on its own and only the two source rows/columns that
    contribute to a destination pixel are gathered. The float32 copy therefore
    stays at one ``(size, size, C)`` frame: a single 16 x 480 x 854 clip would
    otherwise be converted to ~80 MB of float32 *per sample per worker*, which
    is what made the DataLoader workers die with ``MemoryError`` on a laptop.

    args:
        frames: array of shape ``(N, H, W, C)``, uint8 or float
        size: target height and width
    outputs:
        a float32 array of shape ``(N, size, size, C)``
    """
    frames = np.asarray(frames)
    num, height, width, channels = frames.shape

    def _axis_weights(out_len, in_len):
        # align_corners=False mapping, as used by torch/opencv.
        centers = (np.arange(out_len, dtype=np.float32) + 0.5) * (in_len / out_len) - 0.5
        centers = np.clip(centers, 0.0, in_len - 1)
        low = np.floor(centers).astype(np.int64)
        high = np.minimum(low + 1, in_len - 1)
        frac = (centers - low).astype(np.float32)
        return low, high, frac

    row_low, row_high, row_frac = _axis_weights(size, height)
    col_low, col_high, col_frac = _axis_weights(size, width)

    # Interpolate along the width first, then the height, one frame at a time.
    resized = np.empty((num, size, size, channels), dtype=np.float32)
    for index in range(num):
        frame = frames[index]
        left = frame[:, col_low, :].astype(np.float32)
        right = frame[:, col_high, :].astype(np.float32)
        horizontal = left + (right - left) * col_frac[None, :, None]

        top = horizontal[row_low]
        bottom = horizontal[row_high]
        resized[index] = top + (bottom - top) * row_frac[:, None, None]
    return resized


def rotate_frames(frames, degrees):
    """Rotate every frame about its centre with border clamping (pure numpy).

    args:
        frames: float array of shape ``(N, H, W, C)``
        degrees: counter-clockwise rotation angle
    outputs:
        a float array of the same shape; out-of-bounds samples clamp to the
        nearest edge pixel, so constant images stay constant (no black corners)
    """
    frames = np.asarray(frames, dtype=np.float32)
    if degrees == 0.0:
        return frames.copy()

    num, height, width, channels = frames.shape
    theta = np.deg2rad(degrees)
    cos, sin = np.cos(theta), np.sin(theta)
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0

    ys, xs = np.meshgrid(np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij")
    dy, dx = ys - cy, xs - cx
    # Inverse map each output pixel back into the source and nearest-sample.
    src_x = cos * dx + sin * dy + cx
    src_y = -sin * dx + cos * dy + cy
    src_x = np.clip(np.rint(src_x), 0, width - 1).astype(np.int64)
    src_y = np.clip(np.rint(src_y), 0, height - 1).astype(np.int64)

    return frames[:, src_y, src_x, :]


def normalize_frames(frames):
    """Scale to [0,1], apply Kinetics mean/std, and move channels first.

    args:
        frames: array of shape ``(N, H, W, C)``, uint8 (0-255) or float (0-1)
    outputs:
        a float32 array of shape ``(N, C, H, W)``
    """
    frames = np.asarray(frames)
    if frames.dtype == np.uint8:
        frames = frames.astype(np.float32) / 255.0
    else:
        frames = frames.astype(np.float32)
    mean = np.asarray(config.VIDEO.mean, dtype=np.float32)
    std = np.asarray(config.VIDEO.std, dtype=np.float32)
    frames = (frames - mean) / std
    return np.transpose(frames, (0, 3, 1, 2)).astype(np.float32)


class VideoClip:
    """A fixed-length stack of RGB frames plus how long the source clip was."""

    def __init__(self, frames, source_frames, span=1.0):
        self.frames = np.asarray(frames, dtype=np.uint8)
        self.source_frames = int(source_frames)
        self.span = float(span)

    def to_input(self):
        """Return the model-ready tensor of shape ``(C, T, H, W)`` (float32)."""
        normalized = normalize_frames(self.frames)  # (T, C, H, W)
        return np.transpose(normalized, (1, 0, 2, 3))


def cache_path(clip_id, cache_root=config.CACHE_DIR):
    """Return the ``.npz`` cache path for a clip's sampled frames."""
    from pathlib import Path

    return Path(cache_root) / "video" / f"{clip_id}.npz"


def save_clip(clip, clip_id, cache_root=config.CACHE_DIR):
    """Save a :class:`VideoClip` to the frame cache.

    args:
        clip: a :class:`VideoClip`
        clip_id: the clip id (used as the file stem)
        cache_root: root of the feature cache
    outputs:
        the ``Path`` the clip was written to
    """
    path = cache_path(clip_id, cache_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, frames=clip.frames, source_frames=clip.source_frames, span=clip.span
    )
    return path


def load_clip(path):
    """Load a :class:`VideoClip` written by :func:`save_clip`."""
    with np.load(path) as data:
        return VideoClip(
            frames=data["frames"], source_frames=int(data["source_frames"]), span=float(data["span"])
        )


def sample_clip(video_path, num_frames=config.VIDEO.num_frames, size=config.VIDEO.frame_size, span=1.0, offset=0.0):
    """Decode the sampled frames of a video and return a resized :class:`VideoClip`.

    Only the ``num_frames`` indices that survive sampling are decoded (the
    decoder seeks to each one); the whole clip is decoded only when the container
    does not report a usable frame count.

    args:
        video_path: path to an ``.avi`` clip
        num_frames: frames to sample
        size: square output side length
        span: fraction of the clip to sample from
        offset: window position, 0 = start, 1 = end
    outputs:
        a :class:`VideoClip` with ``num_frames`` frames of ``size x size``
    """
    from FinalProject.data import video_io

    total = video_io.frame_count(video_path)
    if total > 0:
        source_frames = total
        indices = uniform_frame_indices(source_frames, num_frames, span=span, offset=offset)
        sampled = video_io.read_frames(video_path, indices)  # (num_frames, H, W, 3)
    else:
        # Unknown frame count: one sequential decode, then index into it.
        frames = video_io.read_frames(video_path)
        source_frames = len(frames)
        indices = uniform_frame_indices(source_frames, num_frames, span=span, offset=offset)
        sampled = frames[indices]

    # Keep the frames as uint8 while resizing: ``resize_frames`` gathers only the
    # needed rows/columns per frame, so a worker never holds a float32 copy of a
    # whole 480p clip.
    resized = resize_frames(sampled, size=size)
    return VideoClip(frames=np.rint(resized).clip(0, 255).astype(np.uint8), source_frames=source_frames, span=span)
