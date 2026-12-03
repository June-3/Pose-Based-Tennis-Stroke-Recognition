"""CPU-only smoke test for the data pipeline (M1).

No dataset, GPU or network access is required: the test fabricates a THETIS
shaped directory tree with empty ``.avi`` files, then checks the scanner, the
player split and the JSON/CSV round-trips.

Run either with pytest::

    pytest tests/test_data_pipeline.py -q

or directly::

    python tests/test_data_pipeline.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from FinalProject import config  # noqa: E402
from FinalProject.data import splits, thetis  # noqa: E402


def build_fake_thetis(root: Path, players: int = config.NUM_PLAYERS, takes: int = 3) -> Path:
    """Create ``<root>/VIDEO_RGB/<class>/p<id>_<token>_s<take>.avi`` for every class.

    This mirrors the real THETIS file names (e.g. ``p10_backhand_s1.avi``): the
    take carries an ``s`` prefix and the tokens are the dataset's short forms.
    """
    short_tokens = {
        "backhand": "backhand",
        "backhand2hands": "backhand2h",
        "backhand_slice": "bslice",
        "backhand_volley": "bvolley",
        "flat_service": "serflat",
        "forehand_flat": "foreflat",
        "forehand_openstands": "foreopen",
        "forehand_slice": "fslice",
        "forehand_volley": "fvolley",
        "kick_service": "serkick",
        "slice_service": "serslice",
        "smash": "smash",
    }
    rgb_root = root / "VIDEO_RGB"
    for class_name in config.CLASS_NAMES:
        class_dir = rgb_root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for player in range(1, players + 1):
            for seq in range(1, takes + 1):
                (class_dir / f"p{player}_{short_tokens[class_name]}_s{seq}.avi").touch()
    return rgb_root


def test_scan_counts_and_classification() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        build_fake_thetis(Path(tmp))
        records = thetis.scan_thetis(Path(tmp))

        assert len(records) == config.EXPECTED_NUM_CLIPS, len(records)
        stats = thetis.summarize(records)
        assert stats["num_players"] == config.NUM_PLAYERS
        assert all(count == config.EXPECTED_CLIPS_PER_CLASS for count in stats["per_class"].values())
        # Folder names win over file tokens, and short tokens are canonicalised.
        assert {record.class_name for record in records} == set(config.CLASS_NAMES)
        assert all(record.rel_path.startswith("VIDEO_RGB/") for record in records)
        # No warnings for a complete dataset.
        assert thetis.validate(records) == []


def test_scan_accepts_video_rgb_dir_directly() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        rgb_root = build_fake_thetis(Path(tmp))
        from_root = thetis.scan_thetis(Path(tmp))
        from_rgb = thetis.scan_thetis(rgb_root)
        assert [r.rel_path for r in from_root] == [r.rel_path for r in from_rgb]


def test_manifest_round_trip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        build_fake_thetis(Path(tmp))
        records = thetis.scan_thetis(Path(tmp))
        manifest = Path(tmp) / "manifest.csv"
        thetis.write_manifest(records, manifest)
        reloaded = thetis.read_manifest(manifest)
        assert reloaded == records
        assert records[0].absolute_path(Path(tmp)).exists()


def test_split_is_disjoint_and_reproducible() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        build_fake_thetis(Path(tmp))
        records = thetis.scan_thetis(Path(tmp))

        first = splits.assign_players(records, seed=config.SEED)
        second = splits.assign_players(records, seed=config.SEED)
        assert first.as_dict() == second.as_dict(), "split must be deterministic for a fixed seed"

        # No player-level leakage and every player used exactly once.
        assert sorted(first.all_players) == list(range(1, config.NUM_PLAYERS + 1))
        assert splits.validate_split(records, first) == []

        total_clips = len(records)
        shares = {
            name: sum(1 for r in records if first.split_of(r.player) == name) / total_clips
            for name in splits.SPLIT_NAMES
        }
        for name, target in config.SPLIT.as_dict().items():
            assert abs(shares[name] - target) < 0.05, (name, shares[name], target)

        coverage = splits.class_coverage(records, first)
        assert all(min(counts) > 0 for counts in coverage.values()), coverage

        other = splits.assign_players(records, seed=config.SEED + 1)
        assert other.as_dict() != first.as_dict(), "a different seed should give a different split"


def test_split_round_trip_and_clip_grouping() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        build_fake_thetis(Path(tmp))
        records = thetis.scan_thetis(Path(tmp))
        assignment = splits.assign_players(records)

        path = Path(tmp) / "splits" / "player_split.json"
        splits.write_splits(assignment, path)
        assert splits.load_splits(path).as_dict() == assignment.as_dict()

        grouped = splits.clips_by_split(records, assignment)
        assert sum(len(clips) for clips in grouped.values()) == len(records)


def test_short_tokens_are_canonical() -> None:
    assert thetis.canonical_class("bslice") == "backhand_slice"
    assert thetis.canonical_class("Backhand2H") == "backhand2hands"
    assert thetis.canonical_class("backhand-slice") == "backhand_slice"
    assert thetis.canonical_class("forehand_openstands") == "forehand_openstands"
    assert thetis.canonical_class("unknown") is None
    assert thetis.parse_clip_filename("p12_serflat_2.avi") == (12, "serflat", 2)
    assert thetis.parse_clip_filename("p3_backhand_slice_1.avi") == (3, "backhand_slice", 1)
    # Real THETIS names carry an "s" take prefix.
    assert thetis.parse_clip_filename("p10_backhand_s1.avi") == (10, "backhand", 1)
    assert thetis.parse_clip_filename("p7_backhand2h_s3.avi") == (7, "backhand2h", 3)


def _run_all() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
