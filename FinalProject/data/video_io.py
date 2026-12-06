"""Reads a video with OpenCV and returns its frames as RGB."""

import numpy as np


def read_frames(video_path):
    """Decode every frame of a clip into an RGB array.

    args:
        video_path: path to a video file readable by OpenCV (e.g. ``.avi``)
    outputs:
        a uint8 array of shape ``(T, H, W, 3)`` in RGB order
    raises:
        RuntimeError: if the file cannot be opened or holds no frames
    """
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")

    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()

    if not frames:
        raise RuntimeError(f"no frames decoded from video: {video_path}")
    return np.stack(frames).astype(np.uint8)
