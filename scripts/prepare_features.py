"""Cache MediaPipe pose features (and optionally sampled video frames) for THETIS.

Run this on the GPU machine after ``scripts/prepare_manifest.py``:

    python scripts/prepare_manifest.py --root data/THETIS
    python scripts/prepare_features.py --kind pose --workers 4

The pose cache is what Model A trains on. Video frames are decoded on the fly
during Model B training (16 frames per clip is cheap to seek), so the video
cache is optional and only useful when the files live on slow storage.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from FinalProject import config  # noqa: E402
from FinalProject.data import pose_features, splits, video_clips  # noqa: E402
from FinalProject.data.thetis import ClipRecord, read_manifest, resolve_rgb_root, scan_thetis  # noqa: E402
from FinalProject.utils import ensure_dir, get_logger, write_json  # noqa: E402

LOGGER = get_logger("scripts.prepare_features")

_EXTRACTOR: "pose_features.PoseExtractor | None" = None


def _get_extractor() -> "pose_features.PoseExtractor":
    """Create one MediaPipe graph per worker process, on first use."""
    global _EXTRACTOR
    if _EXTRACTOR is None:
        _EXTRACTOR = pose_features.PoseExtractor()
    return _EXTRACTOR


def _pose_job(job: tuple[str, str, str, str, bool]) -> tuple[str, str, object]:
    rel_path, clip_id, root, cache_root, force = job
    target = pose_features.cache_path(clip_id, cache_root)
    if target.exists() and not force:
        return clip_id, "skipped", None
    try:
        sequence = pose_features.extract_sequence(Path(root) / rel_path, _get_extractor())
        pose_features.save_sequence(sequence, clip_id, cache_root)
        return clip_id, "ok", sequence.num_frames
    except Exception as error:  # noqa: BLE001 - reported per clip, not fatal
        return clip_id, "failed", f"{type(error).__name__}: {error}"


def _video_job(job: tuple[str, str, str, str, bool]) -> tuple[str, str, object]:
    rel_path, clip_id, root, cache_root, force = job
    target = video_clips.cache_path(clip_id, cache_root)
    if target.exists() and not force:
        return clip_id, "skipped", None
    try:
        clip = video_clips.sample_clip(Path(root) / rel_path)
        video_clips.save_clip(clip, clip_id, cache_root)
        return clip_id, "ok", clip.source_frames
    except Exception as error:  # noqa: BLE001 - reported per clip, not fatal
        return clip_id, "failed", f"{type(error).__name__}: {error}"


def _progress(iterable: Iterable[object], total: int, description: str) -> Iterable[object]:
    """Wrap an iterable in tqdm when available, otherwise log every 50 items."""
    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover - tqdm is in requirements
        done = 0
        for item in iterable:
            yield item
            done += 1
            if done % 50 == 0:
                LOGGER.info("%s: %d/%d", description, done, total)
        return
    yield from tqdm(iterable, total=total, desc=description, unit="clip")


def _select_records(args: argparse.Namespace) -> list[ClipRecord]:
    """Load the manifest (or scan the dataset) and apply the CLI filters."""
    manifest = Path(args.manifest)
    if manifest.exists():
        records = read_manifest(manifest)
        LOGGER.info("Loaded %d clips from %s", len(records), manifest)
    else:
        LOGGER.warning("Manifest %s not found, scanning %s instead", manifest, args.root)
        records = scan_thetis(args.root)

    if args.split.lower() != "all":
        split_file = Path(args.split_file)
        assignment = splits.load_splits(split_file)
        wanted = set(assignment.players.get(args.split.lower(), []))
        if not wanted:
            raise SystemExit(f"Split '{args.split}' is empty or unknown in {split_file}")
        records = [record for record in records if record.player in wanted]
        LOGGER.info("Restricted to split '%s': %d clips from %d players", args.split, len(records), len(wanted))

    if args.limit:
        records = records[: args.limit]
        LOGGER.info("Limited to the first %d clips", args.limit)
    return records


def _run(kind: str, records: Sequence[ClipRecord], root: str, cache_root: str, args: argparse.Namespace) -> dict:
    """Extract one kind of cache and return a summary dictionary."""
    job_fn = _pose_job if kind == "pose" else _video_job
    jobs = [
        (record.rel_path, record.clip_id, root, cache_root, args.force) for record in records
    ]
    results: list[tuple[str, str, object]] = []

    if args.workers <= 1:
        for job in _progress(jobs, len(jobs), f"{kind}"):
            results.append(job_fn(job))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(job_fn, job) for job in jobs]
            for future in _progress(as_completed(futures), len(futures), f"{kind}"):
                results.append(future.result())

    ok = [result for result in results if result[1] == "ok"]
    skipped = [result for result in results if result[1] == "skipped"]
    failed = [result for result in results if result[1] == "failed"]

    for clip_id, status, detail in failed[:20]:
        LOGGER.warning("FAILED %s: %s", clip_id, detail)
    if len(failed) > 20:
        LOGGER.warning("... and %d more failures", len(failed) - 20)

    frames = [detail for _, status, detail in ok if isinstance(detail, int)]
    summary = {
        "kind": kind,
        "clips": len(results),
        "ok": len(ok),
        "skipped": len(skipped),
        "failed": len(failed),
        "frames_mean": float(sum(frames) / len(frames)) if frames else 0.0,
        "failures": [{"clip_id": clip_id, "error": detail} for clip_id, _, detail in failed],
    }
    LOGGER.info(
        "%s cache: %d written, %d already present, %d failed (mean %.1f frames/clip)",
        kind,
        summary["ok"],
        summary["skipped"],
        summary["failed"],
        summary["frames_mean"],
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=str(config.THETIS_ROOT), help="THETIS root or its VIDEO_RGB directory")
    parser.add_argument("--manifest", default=str(config.DATA_ROOT / "manifest.csv"))
    parser.add_argument("--split-file", default=str(config.SPLIT_DIR / f"player_split_seed{config.SEED}.json"))
    parser.add_argument("--split", default="all", choices=["all", *splits.SPLIT_NAMES], help="restrict to one split")
    parser.add_argument("--cache-root", default=str(config.CACHE_DIR))
    parser.add_argument("--kind", default="pose", choices=["pose", "video", "both"])
    parser.add_argument("--workers", type=int, default=1, help="worker processes (1 = sequential)")
    parser.add_argument("--limit", type=int, default=0, help="only the first N clips (smoke runs)")
    parser.add_argument("--force", action="store_true", help="recompute clips that are already cached")
    parser.add_argument("--log-level", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.log_level:
        import logging

        get_logger().setLevel(args.log_level.upper())
        logging.getLogger().setLevel(args.log_level.upper())

    ensure_dir(args.cache_root)
    records = _select_records(args)
    if not records:
        raise SystemExit("No clips matched the filters - check --root / --split")

    # ClipRecord.rel_path is relative to the THETIS root (it already contains
    # VIDEO_RGB/), so normalise --root whether the user passed the dataset root
    # or the VIDEO_RGB directory itself.
    dataset_root = str(resolve_rgb_root(args.root).parent)

    kinds = ["pose", "video"] if args.kind == "both" else [args.kind]
    summaries = []
    for kind in kinds:
        summaries.append(_run(kind, records, dataset_root, args.cache_root, args))

    write_json({"kinds": summaries}, Path(args.cache_root) / "prepare_features_summary.json")
    failed = sum(summary["failed"] for summary in summaries)
    if failed and failed == sum(summary["clips"] for summary in summaries):
        LOGGER.error("Every clip failed - check the dataset paths and the installed packages")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
