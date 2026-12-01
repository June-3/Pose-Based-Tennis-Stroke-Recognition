"""StrokeSense: pose-based tennis stroke recognition.

The package holds everything the notebook imports:

* :mod:`FinalProject.config` -- paths, class table and hyper-parameters.
* :mod:`FinalProject.data`   -- THETIS manifest, player split, feature cache.
* :mod:`FinalProject.models` -- BiLSTM (Model A), R(2+1)D-18 (Model B),
  classical baselines.
* :mod:`FinalProject.train` / :mod:`FinalProject.evaluate` -- shared loops
  and metrics.

Importing the package must stay cheap: sub-modules perform their own heavy
imports (torch, mediapipe, ...) so that utilities such as the split generator
run on a CPU-only machine.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
