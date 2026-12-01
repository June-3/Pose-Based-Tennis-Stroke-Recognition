"""One-command data preparation for the GPU machine.

    python scripts/prepare_manifest.py --root data/THETIS

Steps
-----
1. Scan ``data/THETIS/VIDEO_RGB/<class>/p<id>_<action>_<seq>.avi``.
2. Write ``data/manifest.csv`` (relative paths + player + class).
3. Build the player-level 70/15/15 split into
   ``data/splits/player_split_seed42.json``.
4. Print a summary table and any dataset warnings.

Nothing is trained here and no video is decoded, so the command is cheap
(seconds) and can run before the long feature extraction.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow ``python scripts/prepare_manifest.py`` from the repository root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from FinalProject import config  # noqa: E402
from FinalProject.data import splits, thetis  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan THETIS and build the manifest and player split.")
    parser.add_argument("--root", type=Path, default=config.THETIS_ROOT, help="THETIS root or its VIDEO_RGB dir.")
    parser.add_argument("--manifest", type=Path, default=config.DATA_ROOT / "manifest.csv")
    parser.add_argument(
        "--split-out",
        type=Path,
        default=config.SPLIT_DIR / f"player_split_seed{config.SEED}.json",
    )
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    print(f"[1/3] scanning {args.root} ...")
    records = thetis.scan_thetis(args.root)
    stats = thetis.summarize(records)
    print(f"      clips={stats['num_clips']} players={stats['num_players']}")
    for name in config.CLASS_NAMES:
        print(f"      {name:<22} {stats['per_class'][name]:>4} clips from {stats['players_per_class'][name]:>2} players")

    print(f"[2/3] writing manifest -> {args.manifest}")
    thetis.write_manifest(records, args.manifest)

    print("[3/3] building player-level split ...")
    assignment = splits.assign_players(records, seed=args.seed)
    print(
        f"      players: train={len(assignment.players['train'])} "
        f"val={len(assignment.players['val'])} test={len(assignment.players['test'])}"
    )
    print(splits.split_report(records, assignment))
    splits.write_splits(assignment, args.split_out)
    print(f"      splits -> {args.split_out}")

    warnings = thetis.validate(records) + splits.validate_split(records, assignment)
    if warnings:
        print("\n[warn] dataset checks:")
        for warning in warnings:
            print(f"  - {warning}")
    else:
        print("\nAll dataset checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
