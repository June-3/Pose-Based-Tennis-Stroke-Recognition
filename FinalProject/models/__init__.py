"""Models subpackage: the two classifiers and the classical baselines.

* :mod:`FinalProject.models.baselines` -- random guessing and a Random Forest
  on pose summary statistics.
* :mod:`FinalProject.models.bilstm`    -- Model A: 2-layer bidirectional LSTM.
* :mod:`FinalProject.models.r2plus1d`  -- Model B: Kinetics-pretrained R(2+1)D-18.

Both neural models expose ``forward(x) -> (batch, 12)`` logits so the shared
training and evaluation loops treat them the same way.
"""

from FinalProject.models import baselines, bilstm, r2plus1d

__all__ = [
    "baselines",
    "bilstm",
    "r2plus1d",
]
