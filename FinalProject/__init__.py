"""StrokeSense: pose-based tennis stroke recognition (ENSF 519 final project).

The package is organised into subpackages the notebooks and scripts import:

* :mod:`FinalProject.config` -- paths, class table and hyper-parameters.
* :mod:`FinalProject.utils`  -- seeding, logging and JSON/CSV helpers.
* :mod:`FinalProject.data`   -- THETIS manifest, player split and input pipelines.
* :mod:`FinalProject.models` -- the two classifiers and the classical baselines.

Heavy dependencies (torch, mediapipe, OpenCV) are imported lazily inside the
functions that use them, so importing the package stays cheap.
"""

from FinalProject import config, data, utils

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "config",
    "utils",
    "data",
]
