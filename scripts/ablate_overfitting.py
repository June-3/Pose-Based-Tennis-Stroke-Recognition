"""Overfitting ablation for Model A (BiLSTM): five regularisers vs. the base recipe.

Each variant changes exactly one thing relative to the base recipe in
``config.POSE_TRAIN`` / ``config.AUGMENT``, and every variant is trained with
several seeds because the 8-player validation split is small (288 clips) and a
single run is too noisy to rank recipes.  The winner is picked on **mean
validation macro-F1**; test numbers are reported alongside but never used to
choose.

    uv run python scripts/ablate_overfitting.py                 # all variants, seeds 42-44
    uv run python scripts/ablate_overfitting.py --variants base,mixup --seeds 42

Writes one ``results/ablation/runs_s<seed>.json`` per seed (so seeds can run as
parallel processes; finished runs are skipped on restart), the merged
``results/ablation/summary.json``, and per-run histories under
``outputs/ablation/``.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from FinalProject import config, evaluate, training  # noqa: E402
from FinalProject.data import datasets  # noqa: E402
from FinalProject.models import bilstm  # noqa: E402
from FinalProject.utils import ensure_dir, get_logger, read_json, set_seed, write_json  # noqa: E402

LOGGER = get_logger("scripts.ablate_overfitting")

#: One change per variant relative to the base recipe.
VARIANTS = {
    "base": {},
    "regularise": {"dropout": 0.5, "weight_decay": 1e-3},
    "label_smoothing": {"label_smoothing": 0.1},
    "strong_augment": {
        "augment": dataclasses.replace(
            config.AUGMENT, max_rotation_degrees=15.0, time_stretch_min=0.75, time_stretch_max=1.25,
            jitter_std=0.02, scale_min=0.9, scale_max=1.1,
        )
    },
    "mixup": {"mixup_alpha": 0.2},
    "smaller_model": {"hidden_size": 64},
}


def run_variant(name, seed, device, num_workers):
    """Train and score one (variant, seed) pair.

    args:
        name: key of :data:`VARIANTS`
        seed: seed for weight init, shuffling and augmentation
        device: torch device string
        num_workers: DataLoader worker processes
    outputs:
        dict of val/test accuracy and macro-F1, epochs, best epoch, generalisation
        gap and wall-clock seconds
    """
    spec = VARIANTS[name]
    set_seed(seed)
    loaders = datasets.get_pose_loaders(augment=spec.get("augment", config.AUGMENT), num_workers=num_workers, seed=seed)
    model = bilstm.PoseBiLSTM(
        hidden_size=spec.get("hidden_size", config.POSE_TRAIN.hidden_size),
        dropout=spec.get("dropout", config.POSE_TRAIN.dropout),
    )
    started = time.perf_counter()
    model, history = training.train_model(
        model, loaders["train"], loaders["val"],
        epochs=config.POSE_TRAIN.max_epochs, lr=config.POSE_TRAIN.learning_rate,
        weight_decay=spec.get("weight_decay", config.POSE_TRAIN.weight_decay),
        patience=config.POSE_TRAIN.patience, grad_clip=5.0, device=device,
        label_smoothing=spec.get("label_smoothing", 0.0), mixup_alpha=spec.get("mixup_alpha", 0.0),
        log=lambda msg: None,
        checkpoint_path=config.CHECKPOINT_DIR / "ablation" / f"{name}_s{seed}.ckpt",
    )
    seconds = time.perf_counter() - started

    row = {"variant": name, "seed": seed, "epochs": len(history), "train_seconds": seconds,
           "params": sum(p.numel() for p in model.parameters())}
    for split in ("val", "test"):
        y_true, y_pred, _ = evaluate.predict_torch(model, loaders[split], device)
        row[f"{split}_acc"] = evaluate.accuracy(y_true, y_pred)
        row[f"{split}_macro_f1"] = evaluate.macro_f1(y_true, y_pred)
    best = max(history, key=lambda h: h["val_macro_f1"])
    row["best_epoch"] = best["epoch"]
    row["gap_at_best"] = best["val_loss"] - best["train_loss"]  # val minus train loss: overfitting signal
    write_json(history, ensure_dir(config.OUTPUT_DIR / "ablation") / f"history_{name}_s{seed}.json")
    return row


def summarize(rows):
    """Mean +/- std per variant, sorted by mean validation macro-F1.

    args:
        rows: list of per-run dicts from :func:`run_variant`
    outputs:
        list of summary dicts, best first
    """
    import numpy as np

    out = []
    for name in VARIANTS:
        mine = [r for r in rows if r["variant"] == name]
        if not mine:
            continue
        entry = {"variant": name, "runs": len(mine)}
        for key in ("val_acc", "val_macro_f1", "test_acc", "test_macro_f1", "gap_at_best", "epochs"):
            values = np.array([r[key] for r in mine], dtype=float)
            entry[key] = float(values.mean())
            entry[key + "_std"] = float(values.std())
        out.append(entry)
    return sorted(out, key=lambda e: -e["val_macro_f1"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--results-dir", default=str(PROJECT_ROOT / "results" / "ablation"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args(argv)

    import torch

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    results_dir = ensure_dir(args.results_dir)

    for seed in [int(s) for s in args.seeds.split(",")]:
        seed_path = results_dir / f"runs_s{seed}.json"
        for name in [v.strip() for v in args.variants.split(",") if v.strip()]:
            rows = read_json(seed_path) if seed_path.exists() else []
            if any(r["variant"] == name for r in rows):
                LOGGER.info("skip %s seed %d (done)", name, seed)
                continue
            LOGGER.info("=== %s  seed %d ===", name, seed)
            row = run_variant(name, seed, device, args.num_workers)
            LOGGER.info("%s s%d: val_f1 %.3f  test_acc %.3f  epochs %d  gap %.2f",
                        name, seed, row["val_macro_f1"], row["test_acc"], row["epochs"], row["gap_at_best"])
            write_json(rows + [row], seed_path)

    rows = [r for path in sorted(results_dir.glob("runs_s*.json")) for r in read_json(path)]
    write_json({"runs": rows, "summary": summarize(rows)}, results_dir / "summary.json")
    print(f"\n{'variant':<16}{'val F1':>14}{'test acc':>14}{'test F1':>14}{'gap':>7}")
    for e in summarize(rows):
        print(f"{e['variant']:<16}{e['val_macro_f1']:>8.3f}±{e['val_macro_f1_std']:.3f}"
              f"{e['test_acc']:>8.3f}±{e['test_acc_std']:.3f}{e['test_macro_f1']:>8.3f}±{e['test_macro_f1_std']:.3f}"
              f"{e['gap_at_best']:>7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
