"""Shared training loop for Model A (BiLSTM) and Model B (R(2+1)D-18).

Both models are trained the same way so the comparison is fair: Adam, cross
entropy, and early stopping on the validation score.  The loop is model-agnostic
-- it only assumes ``model(x) -> (batch, 12)`` logits -- and returns the model
restored to its best-validation weights plus a per-epoch history.

Two-stage fine-tuning (Model B's head-only then unfreeze) is done by calling
:func:`train_model` twice: first with ``params`` set to the head, then again
with a lower ``lr`` and the unfrozen parameters.
"""

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from FinalProject import config, evaluate


def _as_labels(y, device):
    return torch.as_tensor(np.asarray(y), dtype=torch.long, device=device)


def _mean_loss(model, loader, criterion, device):
    """Mean cross-entropy over a loader (no gradients)."""
    model.eval()
    total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for x, y in loader:
            y = _as_labels(y, device)
            logits = model(x.to(device, non_blocking=True))
            loss_sum += criterion(logits, y).item() * len(y)
            total += len(y)
    return loss_sum / max(total, 1)


def train_model(
    model,
    train_loader,
    val_loader,
    *,
    epochs,
    lr,
    weight_decay=0.0,
    patience=None,
    params=None,
    device="cpu",
    monitor="macro_f1",
    grad_clip=None,
    num_classes=config.NUM_CLASSES,
    log=print,
):
    """Train a model with Adam + early stopping on the validation score.

    args:
        model: a torch module returning ``(batch, num_classes)`` logits
        train_loader, val_loader: DataLoaders of ``(x, y)`` batches
        epochs: maximum number of epochs
        lr: Adam learning rate
        weight_decay: Adam weight decay
        patience: stop after this many epochs without improvement (``None`` = off)
        params: parameters to optimise (``None`` = all model parameters), used to
            train only the head in the first fine-tuning stage
        device: torch device string
        monitor: ``"macro_f1"`` (maximise) or ``"loss"`` (minimise) for early stop
        grad_clip: optional max gradient norm
        num_classes: for the validation macro-F1
        log: where to print progress (``print`` or a logger call)
    outputs:
        ``(model, history)`` -- the model restored to its best-validation weights,
        and a list of per-epoch dicts
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        params if params is not None else model.parameters(), lr=lr, weight_decay=weight_decay
    )

    maximise = monitor == "macro_f1"
    best_score = -np.inf
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0
        # Keep the running loss on the GPU and read it once per epoch: calling
        # ``loss.item()`` every batch forces a device sync that leaves the GPU
        # idle between batches (visible as a sawtooth in nvidia-smi).
        loss_total = torch.zeros((), device=device)
        for x, y in train_loader:
            y = _as_labels(y, device)
            optimizer.zero_grad()
            logits = model(x.to(device, non_blocking=True))
            loss = criterion(logits, y)
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            loss_total += loss.detach() * len(y)
            total += len(y)
        train_loss = (loss_total / max(total, 1)).item()

        y_true, y_pred, _ = evaluate.predict_torch(model, val_loader, device)
        val_loss = _mean_loss(model, val_loader, criterion, device)
        val_acc = evaluate.accuracy(y_true, y_pred)
        val_f1 = evaluate.macro_f1(y_true, y_pred, num_classes)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc, "val_macro_f1": val_f1}
        )
        log(f"epoch {epoch:>3} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | val_acc {val_acc:.3f} | val_f1 {val_f1:.3f}")

        score = val_f1 if maximise else -val_loss
        improved = score > best_score
        if improved:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
            if patience is not None and bad_epochs >= patience:
                log(f"early stop at epoch {epoch} (best epoch {best_epoch})")
                break

    model.load_state_dict(best_state)
    return model, history


def checkpoint_path(name, directory=None):
    """Return the canonical checkpoint path for ``name``.

    Defaults to ``FinalProject/checkpoints/<name>.pt`` (git-ignored).
    """
    base = Path(directory) if directory is not None else config.CHECKPOINT_DIR
    return base / f"{name}.pt"


def save_checkpoint(model, path, *, metadata=None, log=print):
    """Save ``model.state_dict()`` next to a JSON sidecar describing the run.

    Only the weights are written -- not the optimiser state -- so Model B's file
    stays around 125 MB instead of ~375 MB.  The sidecar merges
    :data:`FinalProject.config.RUN_METADATA` (seed, class order, split ratios)
    with ``metadata`` (epochs, validation score, test metrics) and the weight
    count, so a checkpoint found on disk can always be matched to a run.
    """
    from FinalProject.utils import write_json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    torch.save(state, path)

    sidecar = dict(config.RUN_METADATA)
    sidecar.update(metadata or {})
    sidecar.update(
        {
            "checkpoint": path.name,
            "num_parameters": int(sum(tensor.numel() for tensor in state.values())),
            "torch_version": torch.__version__,
        }
    )
    write_json(sidecar, path.with_suffix(".json"))
    log(f"saved checkpoint {path} ({path.stat().st_size / 1024**2:.1f} MB)")
    return path


def load_checkpoint(model, path, *, device="cpu", log=print):
    """Load weights written by :func:`save_checkpoint` back into ``model``."""
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    log(f"loaded checkpoint {path}")
    return model
