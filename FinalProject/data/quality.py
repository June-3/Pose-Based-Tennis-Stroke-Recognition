"""Pose-detection quality audit for THETIS (Layer 3 data correctness).

The manifest scan (Layer 2) only checks file names and counts.  It cannot tell
whether a clip actually decodes or whether MediaPipe finds the player: a clip
where the pose is detected in only a handful of frames still "passes" the count
check but yields garbage features for Model A.  This module measures, per clip,
the fraction of frames with a valid detection and the clip length, then
aggregates per class and flags clips that fail to decode or fall below a
detection threshold.

:func:`summarize_quality` is pure (no video, no MediaPipe) so it is unit-tested
on synthetic entries; :func:`clip_quality` is the per-clip measurement that the
``scripts/check_data.py`` CLI runs over the dataset.
"""

from FinalProject import config


def clip_quality(record, root, extractor):
    """Measure decode success and pose-detection rate for one clip.

    args:
        record: a ``thetis.ClipRecord``
        root: the THETIS dataset root (parent of ``VIDEO_RGB/``)
        extractor: a ``pose_features.PoseExtractor``
    outputs:
        a dict with ``clip_id``, ``class_name``, ``status`` ("ok" or "failed"),
        ``frames``, ``detection_rate`` (fraction of frames with a pose, 0-1),
        and ``error`` (a string when ``status`` is "failed")
    """
    from FinalProject.data import pose_features

    entry = {
        "clip_id": record.clip_id,
        "class_name": record.class_name,
        "status": "ok",
        "frames": 0,
        "detection_rate": 0.0,
        "error": None,
    }
    try:
        sequence = pose_features.extract_sequence(record.absolute_path(root), extractor)
        entry["frames"] = int(sequence.num_frames)
        entry["detection_rate"] = float(sequence.valid.mean()) if sequence.num_frames else 0.0
    except Exception as error:  # noqa: BLE001 - reported per clip, not fatal
        entry["status"] = "failed"
        entry["error"] = f"{type(error).__name__}: {error}"
    return entry


def summarize_quality(entries, min_detection_rate=0.5):
    """Aggregate per-clip quality entries into a dataset report.

    args:
        entries: dicts as returned by :func:`clip_quality`
        min_detection_rate: clips below this detection rate are flagged
    outputs:
        a dict with overall counts, a per-class breakdown, the clips that
        decoded but have a low detection rate, and the clips that failed
    """
    ok = [entry for entry in entries if entry["status"] == "ok"]
    failed = [entry for entry in entries if entry["status"] != "ok"]

    per_class = {}
    for name in config.CLASS_NAMES:
        rows = [entry for entry in ok if entry["class_name"] == name]
        rates = [entry["detection_rate"] for entry in rows]
        frames = [entry["frames"] for entry in rows]
        per_class[name] = {
            "clips": len(rows),
            "mean_detection_rate": (sum(rates) / len(rates)) if rates else 0.0,
            "min_detection_rate": min(rates) if rates else 0.0,
            "mean_frames": (sum(frames) / len(frames)) if frames else 0.0,
        }

    low_detection = sorted(
        (
            {"clip_id": entry["clip_id"], "class_name": entry["class_name"], "detection_rate": entry["detection_rate"]}
            for entry in ok
            if entry["detection_rate"] < min_detection_rate
        ),
        key=lambda item: item["detection_rate"],
    )
    all_rates = [entry["detection_rate"] for entry in ok]
    return {
        "num_clips": len(entries),
        "num_ok": len(ok),
        "num_failed": len(failed),
        "min_detection_rate": min_detection_rate,
        "overall_mean_detection_rate": (sum(all_rates) / len(all_rates)) if all_rates else 0.0,
        "per_class": per_class,
        "low_detection": low_detection,
        "failures": [{"clip_id": entry["clip_id"], "error": entry["error"]} for entry in failed],
    }


def format_report(report):
    """Render a :func:`summarize_quality` report as a fixed-width table string.

    args:
        report: the dict from :func:`summarize_quality`
    outputs:
        a multi-line human-readable string
    """
    lines = [
        f"clips: {report['num_clips']}  ok: {report['num_ok']}  failed: {report['num_failed']}",
        f"overall mean detection rate: {report['overall_mean_detection_rate']:.1%}",
        "",
        f"{'class':<22} {'clips':>5} {'mean':>7} {'min':>7} {'frames':>7}",
        "-" * 52,
    ]
    for name in config.CLASS_NAMES:
        stats = report["per_class"][name]
        lines.append(
            f"{name:<22} {stats['clips']:>5} {stats['mean_detection_rate']:>6.1%} "
            f"{stats['min_detection_rate']:>6.1%} {stats['mean_frames']:>7.1f}"
        )
    if report["low_detection"]:
        lines.append("")
        lines.append(f"{len(report['low_detection'])} clip(s) below {report['min_detection_rate']:.0%} detection:")
        for item in report["low_detection"][:20]:
            lines.append(f"  {item['clip_id']:<28} {item['detection_rate']:.1%} ({item['class_name']})")
    if report["failures"]:
        lines.append("")
        lines.append(f"{len(report['failures'])} clip(s) failed to decode or had no pose:")
        for item in report["failures"][:20]:
            lines.append(f"  {item['clip_id']:<28} {item['error']}")
    return "\n".join(lines)
