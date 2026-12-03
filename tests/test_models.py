"""Forward/shape/trainability smoke tests for Model A and Model B (torch)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False


def test_pose_bilstm_shapes_and_backward() -> None:
    if not HAVE_TORCH:
        print("SKIP: torch not installed")
        return
    from FinalProject import config
    from FinalProject.models import bilstm

    model = bilstm.PoseBiLSTM()
    x = torch.randn(4, config.POSE.seq_len, config.POSE.feature_dim)
    logits = model(x)
    assert tuple(logits.shape) == (4, config.NUM_CLASSES)

    # One optimisation step runs and updates parameters.
    loss = torch.nn.functional.cross_entropy(logits, torch.randint(0, config.NUM_CLASSES, (4,)))
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_r2plus1d_head_and_freezing() -> None:
    if not HAVE_TORCH:
        print("SKIP: torch not installed")
        return
    from FinalProject import config
    from FinalProject.models import r2plus1d

    # pretrained=False avoids the Kinetics download in CI.
    model = r2plus1d.build_r2plus1d(pretrained=False, freeze_backbone=True)

    # Only the new head is trainable in stage 1.
    assert all(not p.requires_grad for p in model.stem.parameters())
    assert all(p.requires_grad for p in model.fc.parameters())

    x = torch.randn(1, 3, 8, 112, 112)
    logits = model(x)
    assert tuple(logits.shape) == (1, config.NUM_CLASSES)

    # Stage 2 unfreezes layer4.
    r2plus1d.unfreeze_last_block(model)
    assert all(p.requires_grad for p in model.layer4.parameters())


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
