"""Single OpenCV-backed video decoder shared by both models.

Model A (pose extraction) and Model B (16-frame sampling) both need raw RGB
frames, so the decode lives in one place.  OpenCV is imported lazily and frames
are converted from its native BGR to RGB, which is what MediaPipe and the
Kinetics normalisation expect.
"""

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
    import cv2  # lazy: OpenCV is only needed on the machine that decodes video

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
