"""StrokeSense: pose-based tennis stroke recognition (ENSF 519 final project).

config: paths and hyperparameters, utils: helpers, data: dataset and
preprocessing, models: baselines, Model A and Model B.
"""

from FinalProject import config, data, utils

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "config",
    "utils",
    "data",
]
