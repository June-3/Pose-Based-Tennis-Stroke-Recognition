"""Smoke test the shared training loop on a tiny synthetic problem (torch)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import numpy as np
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False


def _loaders(num_classes=3, seq_len=8, feat=5, n=48):
    from torch.utils.data import DataLoader, TensorDataset

    rng = np.random.default_rng(0)
    y = rng.integers(0, num_classes, size=n)
    # Make the input linearly separable by class so the loop can actually learn.
    x = rng.normal(0, 0.1, (n, seq_len, feat)).astype(np.float32)
    x[:, :, 0] += y[:, None]
    ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(ds, batch_size=8, shuffle=True), DataLoader(ds, batch_size=8)


class _Tiny(torch.nn.Module if HAVE_TORCH else object):
    def __init__(self, seq_len=8, feat=5, num_classes=3):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(seq_len * feat, num_classes))

    def forward(self, x):
        return self.net(x)


def test_train_model_learns_and_records_history() -> None:
    if not HAVE_TORCH:
        print("SKIP: torch not installed")
        return
    from FinalProject import training

    torch.manual_seed(0)
    train_loader, val_loader = _loaders()
    model, history = training.train_model(
        _Tiny(), train_loader, val_loader, epochs=15, lr=1e-2, patience=10, num_classes=3, log=lambda *a: None
    )

    assert len(history) >= 1
    for row in history:
        assert set(row) == {"epoch", "train_loss", "val_loss", "val_acc", "val_macro_f1"}
        assert np.isfinite(row["train_loss"]) and np.isfinite(row["val_loss"])
    # The separable problem should be learnable well above chance (1/3).
    assert history[-1]["val_acc"] > 0.6


def test_early_stopping_triggers() -> None:
    if not HAVE_TORCH:
        print("SKIP: torch not installed")
        return
    from FinalProject import training

    torch.manual_seed(0)
    train_loader, val_loader = _loaders()
    # lr=0 means no improvement ever, so patience must cut the run short.
    _, history = training.train_model(
        _Tiny(), train_loader, val_loader, epochs=50, lr=0.0, patience=3, num_classes=3, log=lambda *a: None
    )
    assert len(history) < 50, "early stopping should end the run before all epochs"


def test_checkpoint_resumes_and_skips_finished_stage() -> None:
    if not HAVE_TORCH:
        print("SKIP: torch not installed")
        return
    import tempfile

    from FinalProject import training

    quiet = lambda *a: None  # noqa: E731
    torch.manual_seed(0)
    train_loader, val_loader = _loaders()
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "run.ckpt"
        # "Crash" after 3 epochs, then resume to 6: history continues, not restarts.
        training.train_model(_Tiny(), train_loader, val_loader, epochs=3, lr=1e-2,
                             num_classes=3, log=quiet, checkpoint_path=ckpt)
        assert ckpt.exists()
        state = torch.load(ckpt, weights_only=False)
        state["finished"] = False  # epochs=3 marked it done; pretend it was interrupted
        torch.save(state, ckpt)
        _, history = training.train_model(_Tiny(), train_loader, val_loader, epochs=6, lr=1e-2,
                                          num_classes=3, log=quiet, checkpoint_path=ckpt)
        assert [row["epoch"] for row in history] == [1, 2, 3, 4, 5, 6]

        # A finished stage is not re-trained: the saved history comes straight back.
        _, again = training.train_model(_Tiny(), train_loader, val_loader, epochs=6, lr=1e-2,
                                        num_classes=3, log=quiet, checkpoint_path=ckpt)
        assert again == history


def _run_all() -> int:
    if not HAVE_TORCH:
        print("SKIP: torch not installed")
        return 0
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
