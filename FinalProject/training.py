"""Shared training loop for Model A (BiLSTM) and Model B (R(2+1)D-18).

Both models are trained the same way so the comparison is fair: Adam, cross
entropy, and early stopping on the validation score.  The loop is model-agnostic
-- it only assumes ``model(x) -> (batch, 12)`` logits -- and returns the model
restored to its best-validation weights plus a per-epoch history.

Two-stage fine-tuning (Model B's head-only then unfreeze) is done by calling
:func:`train_model` twice: first with ``params`` set to the head, then again
with a lower ``lr`` and the unfrozen parameters.

Crash safety: pass ``checkpoint_path`` and the loop writes its full state
(weights, optimiser, early-stopping counters, history) after every epoch, and
resumes from that file when called again -- so an interrupted run loses at most
one epoch.  A finished stage is marked as such and is not re-trained.
"""

import copy
import os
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
            logits = model(x.to(device))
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
    checkpoint_path=None,
    label_smoothing=0.0,
    mixup_alpha=0.0,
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
        checkpoint_path: optional file for per-epoch state; resumed if it exists
        label_smoothing: soften the training targets by this amount (0 = off)
        mixup_alpha: Beta(alpha, alpha) mixup of input pairs and their labels
            during training (0 = off); validation always uses plain cross-entropy
    outputs:
        ``(model, history)`` -- the model restored to its best-validation weights,
        and a list of per-epoch dicts
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    val_criterion = nn.CrossEntropyLoss()  # comparable val loss across recipes
    mix_rng = np.random.default_rng(config.SEED)
    optimizer = torch.optim.Adam(
        params if params is not None else model.parameters(), lr=lr, weight_decay=weight_decay
    )

    maximise = monitor == "macro_f1"
    best_score = -np.inf if maximise else np.inf
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad_epochs = 0
    history = []
    start_epoch = 1

    if checkpoint_path is not None and Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        best_score, best_state = state["best_score"], state["best_state"]
        best_epoch, bad_epochs, history = state["best_epoch"], state["bad_epochs"], state["history"]
        start_epoch = state["epoch"] + 1
        if state["finished"]:
            log(f"checkpoint {checkpoint_path}: stage already finished (best epoch {best_epoch}), skipping")
            model.load_state_dict(best_state)
            return model, history
        log(f"resuming from {checkpoint_path} at epoch {start_epoch}")

    def _save(epoch, finished):
        if checkpoint_path is None:
            return
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        tmp = f"{checkpoint_path}.tmp"
        torch.save(
            {
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                "best_score": best_score, "best_state": best_state, "best_epoch": best_epoch,
                "bad_epochs": bad_epochs, "history": history, "finished": finished,
            },
            tmp,
        )
        os.replace(tmp, checkpoint_path)  # atomic: a crash mid-write keeps the previous file

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total = 0
        loss_sum = 0.0
        for x, y in train_loader:
            y = _as_labels(y, device)
            optimizer.zero_grad()
            x = x.to(device)
            if mixup_alpha > 0:
                lam = float(mix_rng.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(len(y), device=device)
                logits = model(lam * x + (1 - lam) * x[perm])
                loss = lam * criterion(logits, y) + (1 - lam) * criterion(logits, y[perm])
            else:
                logits = model(x)
                loss = criterion(logits, y)
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            loss_sum += loss.item() * len(y)
            total += len(y)
        train_loss = loss_sum / max(total, 1)

        y_true, y_pred, _ = evaluate.predict_torch(model, val_loader, device)
        val_loss = _mean_loss(model, val_loader, val_criterion, device)
        val_acc = evaluate.accuracy(y_true, y_pred)
        val_f1 = evaluate.macro_f1(y_true, y_pred, num_classes)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc, "val_macro_f1": val_f1}
        )
        log(f"epoch {epoch:>3} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | val_acc {val_acc:.3f} | val_f1 {val_f1:.3f}")

        score = val_f1 if maximise else -val_loss
        improved = score > best_score if maximise else score > best_score
        if improved:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
            if patience is not None and bad_epochs >= patience:
                log(f"early stop at epoch {epoch} (best epoch {best_epoch})")
                _save(epoch, finished=True)
                break
        _save(epoch, finished=epoch == epochs)

    model.load_state_dict(best_state)
    return model, history
