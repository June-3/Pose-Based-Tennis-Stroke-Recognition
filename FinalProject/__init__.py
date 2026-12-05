"""StrokeSense: pose-based tennis stroke recognition (ENSF 519 final project).

The package is organised into subpackages the notebooks and scripts import:

* :mod:`FinalProject.config` -- paths, class table and hyper-parameters.
* :mod:`FinalProject.utils`  -- seeding, logging and JSON/CSV helpers.
* :mod:`FinalProject.data`   -- THETIS manifest, player split and input pipelines.
* :mod:`FinalProject.models` -- the two classifiers and the classical baselines.

Submodules are imported on first access (PEP 562) and the heavy dependencies
(torch, mediapipe, OpenCV, NumPy) live inside the functions that use them, so
``import FinalProject`` stays cheap and works on a machine that only needs the
manifest/split helpers.
"""

import importlib

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "config",
    "utils",
    "data",
    "models",
]

#: Submodules that can be reached lazily as ``FinalProject.<name>``.
_SUBMODULES = frozenset(__all__) - {"__version__"}


def __getattr__(name):
    """Import a submodule on first access, e.g. ``FinalProject.config``."""
    if name in _SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _SUBMODULES)
