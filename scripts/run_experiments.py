"""Train every model and write the main results table (run on the GPU machine).

This is the single command that reproduces the headline numbers.  Prerequisites:

    uv run python scripts/prepare_manifest.py --root data/THETIS
    uv run python scripts/prepare_features.py --kind pose --workers 4   # Model A + forest
    uv run python scripts/run_experiments.py                            # this script

It runs the random baseline, the Random Forest, Model A (BiLSTM) and Model B
(R(2+1)D-18), scores them all through ``FinalProject.evaluate`` on the held-out
test split, and writes:

    results/results.json       accuracy / macro-F1 / per-class / latency per model
    outputs/confusion_<name>.png   one confusion matrix per model
    FinalProject/checkpoints/pose_bilstm.pt, r2plus1d18.pt
                               trained weights + a .json sidecar per model

Pick a subset with ``--models random,forest,pose,video`` (default: all).  Model A
and the forest need the pose cache; Model B decodes video on the fly.  Weights
are saved with ``--checkpoints DIR`` (default ``FinalProject/checkpoints``); pass
``--no-checkpoints`` to skip writing them.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from FinalProject import config, evaluate  # noqa: E402
from FinalProject.data import datasets, splits, thetis  # noqa: E402
from FinalProject.utils import ensure_dir, get_logger, set_seed, write_json  # noqa: E402

LOGGER = get_logger("scripts.run_experiments")


def _device(requested):
    import torch

    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def _test_labels(records, assignment):
    import numpy as np

    test_records = datasets.records_for_split(records, assignment, "test")
    return test_records, np.array([record.label for record in test_records], dtype=np.int64)


def run_random(records, assignment, **_):
    from FinalProject.models import baselines

    _, y_test = _test_labels(records, assignment)
    _, y_train = _test_labels(records, assignment)  # labels only; priors unused when uniform
    model = baselines.RandomBaseline().fit(y_train)
    y_pred = model.predict(len(y_test))
    metrics = evaluate.classification_metrics(y_test, y_pred)
    return metrics, None


def run_forest(records, assignment, cache_root, **_):
    from FinalProject.models import baselines

    train_records = datasets.records_for_split(records, assignment, "train")
    test_records, _ = _test_labels(records, assignment)
    X_train, y_train = baselines.build_pose_dataset(train_records, cache_root)
    X_test, y_test = baselines.build_pose_dataset(test_records, cache_root)

    forest = baselines.make_random_forest().fit(X_train, y_train)
    y_pred = forest.predict(X_test)
    return evaluate.classification_metrics(y_test, y_pred), None


def run_pose(records, assignment, cache_root, device, num_workers, checkpoint_dir, **_):
    from FinalProject import training
    from FinalProject.models import bilstm

    loaders = datasets.get_pose_loaders(cache_root=cache_root, num_workers=num_workers, preload=True)
    model = bilstm.PoseBiLSTM()
    model, history = training.train_model(
        model,
        loaders["train"],
        loaders["val"],
        epochs=config.POSE_TRAIN.max_epochs,
        lr=config.POSE_TRAIN.learning_rate,
        weight_decay=config.POSE_TRAIN.weight_decay,
        patience=config.POSE_TRAIN.patience,
        grad_clip=5.0,
        device=device,
        log=LOGGER.info,
    )
    y_true, y_pred, _ = evaluate.predict_torch(model, loaders["test"], device)
    metrics = evaluate.classification_metrics(y_true, y_pred)
    example, _ = next(iter(loaders["test"]))
    metrics["latency_ms_per_clip"] = evaluate.inference_latency(model, example, device=device)
    metrics["epochs_trained"] = len(history)

    if checkpoint_dir:
        training.save_checkpoint(
            model,
            training.checkpoint_path("pose_bilstm", checkpoint_dir),
            metadata={
                "model": "PoseBiLSTM",
                "epochs_trained": len(history),
                "best_val_macro_f1": max(row["val_macro_f1"] for row in history),
                "test_accuracy": metrics["accuracy"],
                "test_macro_f1": metrics["macro_f1"],
                "device": device,
            },
            log=LOGGER.info,
        )
    return metrics, history


def run_video(records, assignment, root, device, num_workers, checkpoint_dir, **_):
    from FinalProject import training
    from FinalProject.models import r2plus1d

    torch.backends.cudnn.benchmark = True  # fixed 16x112x112 clips: faster kernels
    loaders = datasets.get_video_loaders(root=root, num_workers=num_workers)
    model = r2plus1d.build_r2plus1d(pretrained=True, freeze_backbone=True)

    # Stage 1: train the head only.
    model, hist1 = training.train_model(
        model, loaders["train"], loaders["val"],
        epochs=config.VIDEO_TRAIN.head_epochs, lr=config.VIDEO_TRAIN.head_learning_rate,
        weight_decay=config.VIDEO_TRAIN.weight_decay, params=r2plus1d.head_parameters(model),
        patience=config.VIDEO_TRAIN.patience, device=device, log=LOGGER.info,
    )
    # Stage 2: unfreeze the last block at a lower learning rate.
    stage2_params = r2plus1d.unfreeze_last_block(model)
    model, hist2 = training.train_model(
        model, loaders["train"], loaders["val"],
        epochs=config.VIDEO_TRAIN.finetune_epochs, lr=config.VIDEO_TRAIN.finetune_learning_rate,
        weight_decay=config.VIDEO_TRAIN.weight_decay, params=stage2_params,
        patience=config.VIDEO_TRAIN.patience, device=device, log=LOGGER.info,
    )
    y_true, y_pred, _ = evaluate.predict_torch(model, loaders["test"], device)
    metrics = evaluate.classification_metrics(y_true, y_pred)
    example, _ = next(iter(loaders["test"]))
    metrics["latency_ms_per_clip"] = evaluate.inference_latency(model, example, device=device)
    metrics["epochs_trained"] = len(hist1) + len(hist2)

    if checkpoint_dir:
        training.save_checkpoint(
            model,
            training.checkpoint_path("r2plus1d18", checkpoint_dir),
            metadata={
                "model": "R(2+1)D-18",
                "head_epochs": len(hist1),
                "finetune_epochs": len(hist2),
                "best_val_macro_f1": max(row["val_macro_f1"] for row in hist1 + hist2),
                "test_accuracy": metrics["accuracy"],
                "test_macro_f1": metrics["macro_f1"],
                "device": device,
            },
            log=LOGGER.info,
        )
    return metrics, {"head": hist1, "finetune": hist2}


RUNNERS = {"random": run_random, "forest": run_forest, "pose": run_pose, "video": run_video}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="random,forest,pose,video", help="comma-separated subset of RUNNERS")
    parser.add_argument("--root", default=str(config.THETIS_ROOT))
    parser.add_argument("--manifest", default=str(config.DATA_ROOT / "manifest.csv"))
    parser.add_argument("--split-file", default=str(config.SPLIT_DIR / f"player_split_seed{config.SEED}.json"))
    parser.add_argument("--cache-root", default=str(config.CACHE_DIR))
    parser.add_argument("--results", default=str(PROJECT_ROOT / "results" / "results.json"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--checkpoints",
        default=str(config.CHECKPOINT_DIR),
        help="directory for the saved .pt weights (default: FinalProject/checkpoints)",
    )
    parser.add_argument(
        "--no-checkpoints",
        dest="checkpoints",
        action="store_const",
        const=None,
        help="do not write any weights",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    set_seed(config.SEED)

    records = thetis.read_manifest(args.manifest)
    assignment = splits.load_splits(args.split_file)
    device = _device(args.device)
    LOGGER.info("device=%s  clips=%d", device, len(records))

    shared = dict(
        records=records, assignment=assignment, cache_root=args.cache_root,
        root=args.root, device=device, num_workers=args.num_workers,
        checkpoint_dir=args.checkpoints,
    )

    results = {}
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        if name not in RUNNERS:
            LOGGER.warning("unknown model '%s' (choices: %s)", name, ", ".join(RUNNERS))
            continue
        LOGGER.info("=== %s ===", name)
        started = time.perf_counter()
        metrics, history = RUNNERS[name](**shared)
        metrics["train_seconds"] = time.perf_counter() - started
        results[name] = metrics
        print(f"\n[{name}]\n{evaluate.format_metrics(metrics)}\n")

        matrix = metrics["confusion_matrix"]
        figure = evaluate.plot_confusion_matrix(matrix)
        figure.suptitle(name)
        ensure_dir(config.OUTPUT_DIR)
        figure.savefig(config.OUTPUT_DIR / f"confusion_{name}.png", dpi=120)
        if history is not None:
            write_json(history, config.OUTPUT_DIR / f"history_{name}.json")

    ensure_dir(Path(args.results).parent)
    write_json({"seed": config.SEED, "device": device, "models": results}, args.results)

    print("\n" + "=" * 58)
    print(f"{'model':<10} {'accuracy':>9} {'macro-F1':>9} {'ms/clip':>9}")
    print("-" * 58)
    for name, metrics in results.items():
        latency = metrics.get("latency_ms_per_clip")
        latency_str = f"{latency:.1f}" if latency is not None else "-"
        print(f"{name:<10} {metrics['accuracy']:>8.1%} {metrics['macro_f1']:>9.3f} {latency_str:>9}")
    print(f"\nFull results -> {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
