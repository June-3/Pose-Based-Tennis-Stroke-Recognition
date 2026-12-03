"""Data subpackage: dataset manifest, player split, and model input pipelines.

* :mod:`FinalProject.data.thetis`        -- scan THETIS into a clip manifest.
* :mod:`FinalProject.data.splits`        -- player-level 70/15/15 split.
* :mod:`FinalProject.data.video_io`      -- the shared OpenCV frame decoder.
* :mod:`FinalProject.data.pose_features` -- Model A input pipeline (MediaPipe).
* :mod:`FinalProject.data.video_clips`   -- Model B input pipeline (16 frames).
* :mod:`FinalProject.data.quality`       -- pose-detection quality audit.
"""

from FinalProject.data import pose_features, quality, splits, thetis, video_clips, video_io

__all__ = [
    "thetis",
    "splits",
    "video_io",
    "pose_features",
    "video_clips",
    "quality",
]
