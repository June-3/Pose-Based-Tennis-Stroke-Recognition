"""Models subpackage: the two classifiers and the classical baselines.

* :mod:`FinalProject.models.baselines` -- random guessing and a Random Forest
  on pose summary statistics.

Planned (added as each is implemented):

* ``bilstm.py``   -- Model A: 2-layer bidirectional LSTM over pose sequences.
* ``r2plus1d.py`` -- Model B: Kinetics-pretrained R(2+1)D-18 with a 12-class head.

Each neural model should expose a ``forward(x)`` returning ``(batch, 12)``
logits so the shared training and evaluation loops treat both the same way.
"""

from FinalProject.models import baselines

__all__ = [
    "baselines",
]
