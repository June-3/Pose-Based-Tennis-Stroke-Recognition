"""Data subpackage: dataset manifest and player split (Layer 2).

* :mod:`FinalProject.data.thetis` -- scan THETIS into a clip manifest.
* :mod:`FinalProject.data.splits` -- player-level 70/15/15 split.
"""

from FinalProject.data import splits, thetis

__all__ = [
    "thetis",
    "splits",
]
