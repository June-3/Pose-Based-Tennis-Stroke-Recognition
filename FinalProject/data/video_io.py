"""Single OpenCV-backed video decoder shared by both models.

Model A (pose extraction) and Model B (16-frame sampling) both need raw RGB
frames, so the decode lives in one place.  OpenCV is imported lazily and frames
are converted from its native BGR to RGB, which is what MediaPipe and the
Kinetics normalisation expect.

:func:`read_frames` can seek straight to the requested frame indices instead of
decoding the whole clip.  Model B only ever keeps 16 frames out of a 100-300
frame THETIS clip, so seeking cuts the CPU work per training sample by roughly
an order of magnitude -- which is what lets the GPU stay busy.  When the
container or backend cannot seek reliably (``read`` fails at a requested index)
the function silently falls back to a sequential decode of the whole clip.
"""

import numpy as np


def _decode_all(capture):
    """Drain a capture sequentially into an RGB array."""
    import cv2

    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not frames:
        return None
    return np.stack(frames).astype(np.uint8)


def frame_count(video_path):
    """Return the frame count reported by the container (0 if unknown).

    args:
        video_path: path to a video file readable by OpenCV (e.g. ``.avi``)
    outputs:
        the ``CAP_PROP_FRAME_COUNT`` value as an int -- cheap to query, but some
        backends report 0 or a rounded value, so callers should still handle an
        unknown/too-small count
    raises:
        RuntimeError: if the file cannot be opened
    """
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    try:
        return int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()


def read_frames(video_path, indices=None):
    """Decode a clip into an RGB array, optionally only the requested frames.

    args:
        video_path: path to a video file readable by OpenCV (e.g. ``.avi``)
        indices: optional frame indices to return; ``None`` decodes every frame.
            Indices are clamped to the clip length and may repeat.
    outputs:
        a uint8 array of shape ``(T, H, W, 3)`` in RGB order: ``T`` is the number
        of decoded frames for ``indices=None``, otherwise ``len(indices)`` rows in
        the requested order
    raises:
        RuntimeError: if the file cannot be opened or holds no frames
    """
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")

    try:
        if indices is None:
            frames = _decode_all(capture)
            if frames is None:
                raise RuntimeError(f"no frames decoded from video: {video_path}")
            return frames

        wanted = [int(index) for index in np.asarray(indices).ravel()]
        decoded = {}
        # Seek per unique index: every THETIS frame is a keyframe (MJPEG inside
        # AVI), so a seek costs about as much as one decode.
        for index in sorted(set(wanted)):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                break
            decoded[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if len(decoded) < len(set(wanted)):
            # Seek unsupported / imprecise: decode everything and pick by index.
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frames = _decode_all(capture)
            if frames is None:
                raise RuntimeError(f"no frames decoded from video: {video_path}")
            return frames[np.clip(wanted, 0, len(frames) - 1)]

        return np.stack([decoded[index] for index in wanted]).astype(np.uint8)
    finally:
        capture.release()
