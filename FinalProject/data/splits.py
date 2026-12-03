"""Player-level train/val/test split for THETIS (shared by Model A and Model B).

The split is made over *players*, not clips, so that no subject ever appears in
two splits (a flat vs. slice forehand from the same person would otherwise leak
style information).  Players are shuffled with a fixed seed and then assigned
greedily to whichever split is furthest below its clip-count target, which keeps
the 70/15/15 ratio and every class present in all three splits.  Only the
standard library is used so this runs on a CPU-only machine without numpy.
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path

from FinalProject import config

#: Canonical split order used everywhere (reports, coverage, serialisation).
SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class SplitAssignment:
    """Which players belong to each split, plus the seed that produced it."""

    players: dict
    seed: int = config.SEED

    @property
    def all_players(self):
        """Every assigned player id (across all splits)."""
        return [player for name in SPLIT_NAMES for player in self.players[name]]

    def split_of(self, player):
        """Return the split name a player belongs to, or ``None``."""
        for name in SPLIT_NAMES:
            if player in self.players[name]:
                return name
        return None

    def as_dict(self):
        """Serialisable view with sorted player lists (stable for comparison)."""
        payload = {"seed": self.seed}
        for name in SPLIT_NAMES:
            payload[name] = sorted(self.players[name])
        return payload


def assign_players(records, seed=config.SEED):
    """Assign every player to one split, balancing the clip-count ratio.

    args:
        records: clips from ``thetis.scan_thetis``
        seed: RNG seed for the player shuffle (reproducible per seed)
    outputs:
        a :class:`SplitAssignment`
    """
    clips_per_player = {}
    for record in records:
        clips_per_player[record.player] = clips_per_player.get(record.player, 0) + 1
    players = sorted(clips_per_player)

    order = list(players)
    random.Random(seed).shuffle(order)

    total_clips = sum(clips_per_player.values())
    ratios = config.SPLIT.as_dict()
    remaining = {name: ratios[name] * total_clips for name in SPLIT_NAMES}

    assigned = {name: [] for name in SPLIT_NAMES}
    for player in order:
        target = max(SPLIT_NAMES, key=lambda name: remaining[name])
        assigned[target].append(player)
        remaining[target] -= clips_per_player[player]

    return SplitAssignment(players={name: sorted(assigned[name]) for name in SPLIT_NAMES}, seed=seed)


def clips_by_split(records, assignment):
    """Group clips by the split of their player.

    args:
        records: clips from ``thetis.scan_thetis``
        assignment: a :class:`SplitAssignment`
    outputs:
        a dict mapping each split name to its list of clips
    """
    grouped = {name: [] for name in SPLIT_NAMES}
    for record in records:
        split = assignment.split_of(record.player)
        if split is not None:
            grouped[split].append(record)
    return grouped


def class_coverage(records, assignment):
    """Per-class clip counts in each split.

    args:
        records: clips from ``thetis.scan_thetis``
        assignment: a :class:`SplitAssignment`
    outputs:
        a dict mapping each class name to a ``(train, val, test)`` count tuple
    """
    grouped = clips_by_split(records, assignment)
    coverage = {}
    for class_name in config.CLASS_NAMES:
        coverage[class_name] = tuple(
            sum(1 for record in grouped[name] if record.class_name == class_name) for name in SPLIT_NAMES
        )
    return coverage


def validate_split(records, assignment):
    """Check the split is disjoint, complete and class-covering.

    args:
        records: clips from ``thetis.scan_thetis``
        assignment: a :class:`SplitAssignment`
    outputs:
        a list of warning strings (empty when the split is sound)
    """
    warnings = []
    seen = {}
    for name in SPLIT_NAMES:
        for player in assignment.players[name]:
            if player in seen:
                warnings.append(f"player {player} is in both {seen[player]!r} and {name!r}")
            seen[player] = name

    dataset_players = {record.player for record in records}
    missing = dataset_players - set(seen)
    if missing:
        warnings.append(f"{len(missing)} players are not assigned to any split: {sorted(missing)}")

    for class_name, counts in class_coverage(records, assignment).items():
        empty = [SPLIT_NAMES[i] for i, count in enumerate(counts) if count == 0]
        if empty:
            warnings.append(f"class {class_name!r} is absent from split(s) {empty}")
    return warnings


def split_report(records, assignment):
    """Render a small fixed-width summary table of the split.

    args:
        records: clips from ``thetis.scan_thetis``
        assignment: a :class:`SplitAssignment`
    outputs:
        a multi-line string with per-split player and clip counts and shares
    """
    grouped = clips_by_split(records, assignment)
    total_clips = len(records)
    lines = [f"{'split':<6} {'players':>7} {'clips':>6} {'share':>7}"]
    lines.append("-" * 30)
    for name in SPLIT_NAMES:
        clips = len(grouped[name])
        share = clips / total_clips if total_clips else 0.0
        lines.append(f"{name:<6} {len(assignment.players[name]):>7} {clips:>6} {share:>7.1%}")
    return "\n".join(lines)


def write_splits(assignment, path):
    """Write the split to JSON, creating parent directories.

    args:
        assignment: a :class:`SplitAssignment`
        path: destination ``.json`` file
    outputs:
        the destination ``Path``
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(assignment.as_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path


def load_splits(path):
    """Read a split written by :func:`write_splits`.

    args:
        path: a split ``.json`` file
    outputs:
        a :class:`SplitAssignment`
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    players = {name: list(payload[name]) for name in SPLIT_NAMES}
    return SplitAssignment(players=players, seed=int(payload.get("seed", config.SEED)))
