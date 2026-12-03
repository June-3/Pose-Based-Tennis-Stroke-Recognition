"""Audit THETIS data quality: decode success and pose-detection rate per clip.

Run this on the GPU machine after ``scripts/prepare_manifest.py`` to confirm the
data is usable (Layer 3 of the data-correctness checks), not just present:

    uv run python scripts/check_data.py --root data/THETIS --workers 4

It decodes every clip, runs MediaPipe pose, and reports per-class detection
rates plus any clip that fails to decode or whose pose is detected in fewer than
``--min-detection-rate`` of its frames.  The full report is written to
``data/cache/data_quality_report.json`` so the numbers are reproducible and can
go straight into the final report.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from FinalProject import config  # noqa: E402
from FinalProject.data import quality  # noqa: E402
from FinalProject.data.thetis import read_manifest, resolve_rgb_root, scan_thetis  # noqa: E402
from FinalProject.utils import get_logger, write_json  # noqa: E402

LOGGER = get_logger("scripts.check_data")

_EXTRACTOR = None


def _get_extractor():
    """Create one MediaPipe graph per worker process, on first use."""
    global _EXTRACTOR
    if _EXTRACTOR is None:
        from FinalProject.data import pose_features

        _EXTRACTOR = pose_features.PoseExtractor()
    return _EXTRACTOR


def _job(job):
    rel_path, clip_id, class_name, root = job
    from FinalProject.data.thetis import ClipRecord

    record = ClipRecord(clip_id=clip_id, player=0, class_name=class_name, rel_path=rel_path)
    return quality.clip_quality(record, root, _get_extractor())


def _records(args):
    manifest = Path(args.manifest)
    if manifest.exists():
        records = read_manifest(manifest)
        LOGGER.info("Loaded %d clips from %s", len(records), manifest)
    else:
        LOGGER.warning("Manifest %s not found, scanning %s instead", manifest, args.root)
        records = scan_thetis(args.root)
    if args.limit:
        records = records[: args.limit]
    return records


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=str(config.THETIS_ROOT), help="THETIS root or its VIDEO_RGB directory")
    parser.add_argument("--manifest", default=str(config.DATA_ROOT / "manifest.csv"))
    parser.add_argument("--report", default=str(config.CACHE_DIR / "data_quality_report.json"))
    parser.add_argument("--min-detection-rate", type=float, default=0.5, help="flag clips below this rate")
    parser.add_argument("--workers", type=int, default=1, help="worker processes (1 = sequential)")
    parser.add_argument("--limit", type=int, default=0, help="only the first N clips (smoke runs)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    records = _records(args)
    if not records:
        raise SystemExit("No clips matched - check --root / --manifest")

    dataset_root = str(resolve_rgb_root(args.root).parent)
    jobs = [(record.rel_path, record.clip_id, record.class_name, dataset_root) for record in records]

    entries = []
    if args.workers <= 1:
        for index, job in enumerate(jobs, start=1):
            entries.append(_job(job))
            if index % 50 == 0:
                LOGGER.info("audited %d/%d clips", index, len(jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(_job, job) for job in jobs]
            for index, future in enumerate(as_completed(futures), start=1):
                entries.append(future.result())
                if index % 50 == 0:
                    LOGGER.info("audited %d/%d clips", index, len(jobs))

    report = quality.summarize_quality(entries, min_detection_rate=args.min_detection_rate)
    write_json(report, args.report)
    print(quality.format_report(report))
    LOGGER.info("Full report written to %s", args.report)
    return 1 if report["num_failed"] == report["num_clips"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
