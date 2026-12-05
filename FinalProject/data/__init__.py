"""Data subpackage: dataset manifest, player split, and model input pipelines.

* :mod:`FinalProject.data.thetis`        -- scan THETIS into a clip manifest.
* :mod:`FinalProject.data.splits`        -- player-level 70/15/15 split.
* :mod:`FinalProject.data.video_io`      -- the shared OpenCV frame decoder.
* :mod:`FinalProject.data.pose_features` -- Model A input pipeline (MediaPipe).
* :mod:`FinalProject.data.video_clips`   -- Model B input pipeline (16 frames).
* :mod:`FinalProject.data.quality`       -- pose-detection quality audit.
* :mod:`FinalProject.data.datasets`      -- serving DataLoaders for both models.

Modules are imported on first access (PEP 562), so ``from FinalProject.data
import splits`` does not drag in NumPy, MediaPipe, OpenCV or torch.
"""

import importlib

__all__ = [
    "thetis",
    "splits",
    "video_io",
    "pose_features",
    "video_clips",
    "quality",
    "datasets",
]

_SUBMODULES = frozenset(__all__)


def __getattr__(name):
    """Import a submodule on first access, e.g. ``FinalProject.data.splits``."""
    if name in _SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _SUBMODULES)
