"""Scan the THETIS dataset into a clip manifest for StrokeSense (Model A and Model B).

THETIS ships as ``<root>/VIDEO_RGB/<class>/p<player>_<action>_<seq>.avi``.  This
module walks that tree, parses the player and class of every clip, and writes a
flat CSV manifest that the split and feature-caching steps read back.  Folder
names are authoritative for the class; the short action token inside the file
name is only used as a cross-check and is canonicalised through
``config.CLASS_ALIASES``.
"""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from FinalProject import config

#: ``p<player>_<token>_s<take>.avi`` in the real THETIS release (e.g.
#: ``p10_backhand_s1.avi``); a bare numeric take (``..._1``) is also accepted.
#: The token may itself contain underscores (for example ``backhand_slice``),
#: so the player and take are anchored to the ends and the token is whatever is
#: left in the middle.  The ``s`` take prefix is optional.
_FILENAME_RE = re.compile(r"^p(\d+)_(.+)_s?(\d+)$", re.IGNORECASE)


@dataclass(frozen=True)
class ClipRecord:
    """One RGB clip: its id, player, class and path relative to the THETIS root."""

    clip_id: str
    player: int
    class_name: str
    rel_path: str

    @property
    def label(self):
        """Integer class label (index into ``config.CLASS_NAMES``)."""
        return config.CLASS_TO_IDX[self.class_name]

    def absolute_path(self, root):
        """Resolve the clip against a dataset ``root`` directory.

        args:
            root: the THETIS root (the parent of ``VIDEO_RGB/``)
        outputs:
            a ``Path`` to the ``.avi`` file on disk
        """
        return Path(root) / self.rel_path


def canonical_class(token):
    """Map a folder name or file-name action token to a canonical class name.

    args:
        token: a class folder name or short action token, any case, with
            ``-`` or ``_`` word separators
    outputs:
        the canonical class name, or ``None`` if the token is not recognised
    """
    key = token.strip().lower().replace("-", "_")
    return config.CLASS_ALIASES.get(key)


def parse_clip_filename(name):
    """Split a THETIS file name into its player, action token and sequence.

    args:
        name: a file name such as ``p12_serflat_2.avi`` (the extension is
            optional)
    outputs:
        a ``(player, token, sequence)`` tuple of ``(int, str, int)``, or
        ``None`` if the name does not match the THETIS pattern
    """
    stem = Path(name).stem
    match = _FILENAME_RE.match(stem)
    if match is None:
        return None
    player, token, sequence = match.groups()
    return int(player), token, int(sequence)


def resolve_rgb_root(root):
    """Return the ``VIDEO_RGB`` directory whether given it or its parent.

    args:
        root: the THETIS root or its ``VIDEO_RGB`` sub-directory
    outputs:
        a ``Path`` to the ``VIDEO_RGB`` directory
    """
    root = Path(root)
    if root.name == config.THETIS_RGB_DIRNAME:
        return root
    return root / config.THETIS_RGB_DIRNAME


def scan_thetis(root):
    """Scan the dataset tree into a sorted list of :class:`ClipRecord`.

    args:
        root: the THETIS root or its ``VIDEO_RGB`` directory
    outputs:
        clips ordered by (class, player, sequence); ``rel_path`` is always
        relative to the dataset root and starts with ``VIDEO_RGB/``
    """
    rgb_root = resolve_rgb_root(root)
    records = []
    for class_name in config.CLASS_NAMES:
        class_dir = rgb_root / class_name
        if not class_dir.is_dir():
            continue
        found = []
        for path in class_dir.glob("*.avi"):
            parsed = parse_clip_filename(path.name)
            if parsed is None:
                continue
            player, _token, sequence = parsed
            found.append((player, sequence, path))
        for player, sequence, path in sorted(found, key=lambda item: (item[0], item[1], item[2].name)):
            rel_path = f"{config.THETIS_RGB_DIRNAME}/{class_name}/{path.name}"
            records.append(
                ClipRecord(clip_id=path.stem, player=player, class_name=class_name, rel_path=rel_path)
            )
    return records


def summarize(records):
    """Count clips and players overall and per class.

    args:
        records: clips from :func:`scan_thetis`
    outputs:
        a dict with ``num_clips``, ``num_players``, ``per_class`` and
        ``players_per_class``
    """
    per_class = {name: 0 for name in config.CLASS_NAMES}
    players_per_class = {name: set() for name in config.CLASS_NAMES}
    players = set()
    for record in records:
        per_class[record.class_name] += 1
        players_per_class[record.class_name].add(record.player)
        players.add(record.player)
    return {
        "num_clips": len(records),
        "num_players": len(players),
        "per_class": per_class,
        "players_per_class": {name: len(ids) for name, ids in players_per_class.items()},
    }


def validate(records):
    """Check a freshly scanned dataset against the expected THETIS counts.

    args:
        records: clips from :func:`scan_thetis`
    outputs:
        a list of human-readable warning strings (empty when everything checks
        out); nothing is raised so callers can scan a partial download
    """
    warnings = []
    stats = summarize(records)
    if stats["num_clips"] != config.EXPECTED_NUM_CLIPS:
        warnings.append(f"expected {config.EXPECTED_NUM_CLIPS} clips, found {stats['num_clips']}")
    if stats["num_players"] != config.NUM_PLAYERS:
        warnings.append(f"expected {config.NUM_PLAYERS} players, found {stats['num_players']}")
    for name in config.CLASS_NAMES:
        count = stats["per_class"][name]
        if count != config.EXPECTED_CLIPS_PER_CLASS:
            warnings.append(f"class {name!r}: expected {config.EXPECTED_CLIPS_PER_CLASS} clips, found {count}")
    return warnings


_MANIFEST_FIELDS = ("clip_id", "player", "class_name", "rel_path")


def write_manifest(records, path):
    """Write the records to a CSV manifest, creating parent directories.

    args:
        records: clips from :func:`scan_thetis`
        path: destination ``.csv`` file
    outputs:
        the destination ``Path``
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_MANIFEST_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "clip_id": record.clip_id,
                    "player": record.player,
                    "class_name": record.class_name,
                    "rel_path": record.rel_path,
                }
            )
    return path


def read_manifest(path):
    """Read a manifest written by :func:`write_manifest` back into records.

    args:
        path: a CSV manifest file
    outputs:
        a list of :class:`ClipRecord` in file order (equal to the list that was
        written)
    """
    records = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            records.append(
                ClipRecord(
                    clip_id=row["clip_id"],
                    player=int(row["player"]),
                    class_name=row["class_name"],
                    rel_path=row["rel_path"],
                )
            )
    return records
