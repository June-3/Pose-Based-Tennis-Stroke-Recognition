"""Small shared helpers: seeding, logging, JSON/CSV IO and formatting.

Kept dependency-free (standard library only) so it can be imported
everywhere, including CPU-only utility scripts.
"""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

LOGGER_NAME = "strokesense"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a configured logger.

    The logger is idempotent: calling it twice does not duplicate handlers.
    """
    logger = logging.getLogger(LOGGER_NAME if name is None else f"{LOGGER_NAME}.{name}")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(os.environ.get("STROKESENSE_LOG_LEVEL", "INFO").upper())
        logger.propagate = False
    return logger


def set_seed(seed: int) -> None:
    """Seed ``random`` and, when available, ``numpy`` and ``torch``.

    torch/numpy are imported lazily so that pure path utilities do not pay
    their import cost (or fail) on a machine without them.
    """
    random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))

    try:  # pragma: no cover - optional dependency
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:  # pragma: no cover - optional dependency
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dir(path: Path | str) -> Path:
    """Create ``path`` (and parents) if needed and return it as a ``Path``."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_json(payload: Any, path: Path | str) -> Path:
    """Write ``payload`` as UTF-8 JSON, creating parent directories."""
    destination = Path(path)
    ensure_dir(destination.parent)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return destination


def read_json(path: Path | str) -> Any:
    """Read a UTF-8 JSON file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def format_count_table(rows: Mapping[str, Sequence[object]], headers: Sequence[str]) -> str:
    """Render a small fixed-width table (used for split / class summaries).

    ``rows`` maps a row label (for example a split name) to its cells; the
    number of cells must match ``len(headers)``.
    """
    label_width = max([len("split"), *(len(str(key)) for key in rows)])
    widths = [
        max([len(str(header)), *(len(str(row[index])) for row in rows.values())])
        for index, header in enumerate(headers)
    ]

    def render(cells: Iterable[object]) -> str:
        return "  ".join(str(cell).rjust(width) for cell, width in zip(cells, widths))

    separator = "-" * (label_width + 2 + sum(widths) + 2 * (len(widths) - 1))
    lines = [f"{'split'.ljust(label_width)}  {render(headers)}", separator]
    for label, row in rows.items():
        lines.append(f"{str(label).ljust(label_width)}  {render(row)}")
    return "\n".join(lines)
