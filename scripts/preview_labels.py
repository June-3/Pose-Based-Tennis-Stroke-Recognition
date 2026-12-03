"""Save a labelled gallery: one sample frame per class, label underneath.

A quick visual sanity check that the folder-based labels match what the player
is actually doing.  Run it where THETIS lives:

    uv run python scripts/preview_labels.py --root data/THETIS

It samples a frame from one clip per class and lays them in a grid, writing
``outputs/label_preview.png``.  The two functions below (:func:`sample_frames`
and :func:`make_gallery`) are also importable, so the same figure can be shown
inline in the notebook.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from FinalProject import config  # noqa: E402
from FinalProject.data.thetis import read_manifest, resolve_rgb_root, scan_thetis  # noqa: E402
from FinalProject.utils import ensure_dir, get_logger  # noqa: E402

LOGGER = get_logger("scripts.preview_labels")


def sample_frames(records, root, per_class=1, frame_fraction=0.5):
    """Pick clips and decode one representative frame from each.

    args:
        records: clips from ``thetis.scan_thetis`` / ``read_manifest``
        root: the THETIS dataset root (parent of ``VIDEO_RGB/``)
        per_class: how many clips to sample from each class
        frame_fraction: which frame to grab, 0.0 = first ... 1.0 = last
    outputs:
        a list of ``(label, class_name, clip_id, frame)`` tuples, where
        ``frame`` is an ``(H, W, 3)`` uint8 RGB image (``None`` if the clip
        could not be decoded)
    """
    from FinalProject.data import video_io

    by_class = {name: [] for name in config.CLASS_NAMES}
    for record in records:
        by_class[record.class_name].append(record)

    samples = []
    for name in config.CLASS_NAMES:
        chosen = sorted(by_class[name], key=lambda r: r.clip_id)[:per_class]
        for record in chosen:
            frame = None
            try:
                frames = video_io.read_frames(record.absolute_path(root))
                frame = frames[int(frame_fraction * (len(frames) - 1))]
            except Exception as error:  # noqa: BLE001 - drawn as a blank tile
                LOGGER.warning("could not decode %s: %s", record.clip_id, error)
            samples.append((config.CLASS_TO_IDX[name], name, record.clip_id, frame))
    return samples


def make_gallery(samples, ncols=4):
    """Lay sampled frames in a grid with the label under each image.

    args:
        samples: tuples from :func:`sample_frames`
        ncols: number of columns in the grid
    outputs:
        a matplotlib ``Figure``
    """
    import matplotlib.pyplot as plt
    import numpy as np

    count = len(samples)
    nrows = (count + ncols - 1) // ncols
    figure, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3.2 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (label, name, clip_id, frame) in zip(axes, samples):
        if frame is None:
            ax.text(0.5, 0.5, "decode failed", ha="center", va="center")
            ax.set_facecolor("#f0f0f0")
        else:
            ax.imshow(frame)
        ax.set_xticks([])
        ax.set_yticks([])
        # The label sits underneath the image.
        ax.set_xlabel(f"{label}:  {name}\n{clip_id}", fontsize=9)
    for ax in axes[count:]:
        ax.axis("off")

    figure.suptitle("THETIS - one sample frame per class (label underneath)", fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    return figure


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=str(config.THETIS_ROOT), help="THETIS root or its VIDEO_RGB directory")
    parser.add_argument("--manifest", default=str(config.DATA_ROOT / "manifest.csv"))
    parser.add_argument("--out", default=str(config.OUTPUT_DIR / "label_preview.png"))
    parser.add_argument("--per-class", type=int, default=1, help="clips sampled per class")
    parser.add_argument("--frame-fraction", type=float, default=0.5, help="0=first frame ... 1=last frame")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    manifest = Path(args.manifest)
    if manifest.exists():
        records = read_manifest(manifest)
    else:
        LOGGER.warning("Manifest %s not found, scanning %s instead", manifest, args.root)
        records = scan_thetis(args.root)
    if not records:
        raise SystemExit("No clips found - check --root / --manifest")

    dataset_root = resolve_rgb_root(args.root).parent
    samples = sample_frames(records, dataset_root, per_class=args.per_class, frame_fraction=args.frame_fraction)

    figure = make_gallery(samples)
    ensure_dir(Path(args.out).parent)
    figure.savefig(args.out, dpi=120)
    print(f"wrote {args.out} ({len(samples)} tiles)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
