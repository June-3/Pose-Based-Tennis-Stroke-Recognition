"""Shared evaluation for every StrokeSense model (baselines, Model A, Model B).

So the baseline, the BiLSTM and the R(2+1)D-18 are judged identically, all
scoring goes through here.  The metric functions take plain label arrays and are
pure numpy (no torch, no sklearn), so they are unit-testable and match
``sklearn``'s macro-averaging with ``zero_division=0``:

* :func:`accuracy`, :func:`macro_f1`, :func:`confusion_matrix`,
  :func:`per_class_report`, bundled by :func:`classification_metrics`.

Two torch helpers turn a model + DataLoader into those label arrays
(:func:`predict_torch`) and measure forward-pass latency
(:func:`inference_latency`); torch is imported lazily inside them.
"""

from pathlib import Path

import numpy as np

from FinalProject import config


def accuracy(y_true, y_pred):
    """Fraction of correct predictions.

    args:
        y_true: int label array of shape ``(N,)``
        y_pred: int prediction array of shape ``(N,)``
    outputs:
        accuracy in ``[0, 1]``
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float((y_true == y_pred).mean()) if len(y_true) else 0.0


def confusion_matrix(y_true, y_pred, num_classes=config.NUM_CLASSES):
    """Confusion matrix with ``cm[i, j]`` = count of true ``i`` predicted ``j``.

    args:
        y_true: int label array of shape ``(N,)``
        y_pred: int prediction array of shape ``(N,)``
        num_classes: number of classes
    outputs:
        an int array of shape ``(num_classes, num_classes)``
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


def per_class_report(y_true, y_pred, num_classes=config.NUM_CLASSES):
    """Per-class precision, recall, F1 and support.

    args:
        y_true: int label array of shape ``(N,)``
        y_pred: int prediction array of shape ``(N,)``
        num_classes: number of classes
    outputs:
        a dict of arrays, each of shape ``(num_classes,)``:
        ``precision``, ``recall``, ``f1``, ``support``
    """
    matrix = confusion_matrix(y_true, y_pred, num_classes)
    tp = np.diag(matrix).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)
    actual = matrix.sum(axis=1).astype(np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(actual > 0, tp / actual, 0.0)
        denom = precision + recall
        f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": actual.astype(np.int64)}


def macro_f1(y_true, y_pred, num_classes=config.NUM_CLASSES):
    """Unweighted mean of the per-class F1 scores.

    args:
        y_true: int label array of shape ``(N,)``
        y_pred: int prediction array of shape ``(N,)``
        num_classes: number of classes
    outputs:
        macro-averaged F1 in ``[0, 1]``
    """
    return float(per_class_report(y_true, y_pred, num_classes)["f1"].mean())


def classification_metrics(y_true, y_pred, num_classes=config.NUM_CLASSES, class_names=config.CLASS_NAMES):
    """Bundle the headline metrics every model reports.

    args:
        y_true: int label array of shape ``(N,)``
        y_pred: int prediction array of shape ``(N,)``
        num_classes: number of classes
        class_names: names for the per-class rows
    outputs:
        a dict with ``accuracy``, ``macro_f1``, ``per_class`` (a dict keyed by
        class name) and ``confusion_matrix`` (a nested list)
    """
    report = per_class_report(y_true, y_pred, num_classes)
    per_class = {
        name: {
            "precision": float(report["precision"][i]),
            "recall": float(report["recall"][i]),
            "f1": float(report["f1"][i]),
            "support": int(report["support"][i]),
        }
        for i, name in enumerate(class_names)
    }
    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": float(report["f1"].mean()),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, num_classes).tolist(),
    }


def format_metrics(metrics, class_names=config.CLASS_NAMES):
    """Render :func:`classification_metrics` as a fixed-width table string."""
    lines = [
        f"accuracy: {metrics['accuracy']:.1%}    macro-F1: {metrics['macro_f1']:.3f}",
        "",
        f"{'class':<22} {'prec':>6} {'recall':>7} {'f1':>6} {'n':>5}",
        "-" * 50,
    ]
    for name in class_names:
        row = metrics["per_class"][name]
        lines.append(f"{name:<22} {row['precision']:>6.2f} {row['recall']:>7.2f} {row['f1']:>6.2f} {row['support']:>5}")
    return "\n".join(lines)


def predict_torch(model, loader, device="cpu"):
    """Run a torch model over a DataLoader and collect labels and predictions.

    args:
        model: a torch module returning ``(batch, num_classes)`` logits
        loader: a DataLoader yielding ``(x, y)`` batches
        device: torch device string
    outputs:
        ``(y_true, y_pred, y_prob)`` numpy arrays; ``y_prob`` is the softmax of
        shape ``(N, num_classes)``
    """
    import torch

    model.eval().to(device)
    true, pred, prob = [], [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            probabilities = torch.softmax(logits, dim=1)
            prob.append(probabilities.cpu().numpy())
            pred.append(probabilities.argmax(dim=1).cpu().numpy())
            true.append(np.asarray(y))
    return np.concatenate(true), np.concatenate(pred), np.concatenate(prob)


def inference_latency(model, example_input, repeats=50, warmup=5, device="cpu"):
    """Measure mean forward-pass latency, in milliseconds per clip.

    args:
        model: a torch module
        example_input: one input batch tensor ``(B, ...)``
        repeats: timed forward passes
        warmup: untimed forward passes first (fills caches / lazy init)
        device: torch device string
    outputs:
        mean latency in milliseconds **per clip** (batch time / batch size)
    """
    import time

    import torch

    model.eval().to(device)
    x = example_input.to(device)
    batch_size = x.shape[0]
    is_cuda = device.startswith("cuda")
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if is_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            model(x)
        if is_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    return (elapsed / repeats) / batch_size * 1000.0


def plot_confusion_matrix(matrix, class_names=config.CLASS_NAMES, normalize=True):
    """Draw a confusion matrix heatmap (for the notebook).

    args:
        matrix: a ``(C, C)`` array or nested list (from :func:`confusion_matrix`)
        class_names: axis tick labels
        normalize: divide each row by its support (show recall per class)
    outputs:
        a matplotlib ``Figure``
    """
    import matplotlib.pyplot as plt

    matrix = np.asarray(matrix, dtype=np.float64)
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)

    figure, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    figure.colorbar(image, ax=ax, fraction=0.046)
    figure.tight_layout()
    return figure


def plot_history(history, title=None):
    """Plot per-epoch training curves returned by ``training.train_model``.

    args:
        history: list of per-epoch dicts (``train_loss``, ``val_loss``,
            ``val_acc``, ``val_macro_f1``); several stages can be concatenated
        title: optional figure title
    outputs:
        matplotlib Figure with a loss panel and a validation-score panel
    """
    import matplotlib.pyplot as plt

    epochs = np.arange(1, len(history) + 1)
    fig, (ax_loss, ax_score) = plt.subplots(1, 2, figsize=(11, 4))
    ax_loss.plot(epochs, [h["train_loss"] for h in history], label="train")
    ax_loss.plot(epochs, [h["val_loss"] for h in history], label="val")
    ax_loss.set_xlabel("epoch"); ax_loss.set_ylabel("cross-entropy"); ax_loss.set_title("loss"); ax_loss.legend()
    ax_score.plot(epochs, [h["val_acc"] for h in history], label="val accuracy")
    ax_score.plot(epochs, [h["val_macro_f1"] for h in history], label="val macro-F1")
    ax_score.set_xlabel("epoch"); ax_score.set_ylim(0, 1); ax_score.set_title("validation"); ax_score.legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def record_result(name, metrics, path=None):
    """Merge one model's metrics into the shared results file.

    Lets the notebooks and ``scripts/run_experiments.py`` fill the same table
    that ``03_evaluation`` reads, without one overwriting the other.

    args:
        name: model key (``random``, ``forest``, ``pose``, ``video``)
        metrics: dict from :func:`classification_metrics` (plus extras)
        path: results JSON (default ``results/results.json``)
    outputs:
        path of the updated file
    """
    from FinalProject.utils import read_json, write_json

    path = config.PROJECT_ROOT / "results" / "results.json" if path is None else path
    payload = read_json(path) if Path(path).exists() else {"seed": config.SEED, "models": {}}
    payload.setdefault("models", {})[name] = metrics
    return write_json(payload, path)
