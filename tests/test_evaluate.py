"""Tests for the shared evaluation metrics (pure numpy, plus a torch helper)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import torch  # noqa: F401

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False


# Hand-worked example (3 classes):
#   true = [0,0,1,1,2]   pred = [0,1,1,1,2]
#   accuracy = 4/5 = 0.8
#   class0 f1 = 0.6667, class1 f1 = 0.8, class2 f1 = 1.0 -> macro = 0.8222
Y_TRUE = [0, 0, 1, 1, 2]
Y_PRED = [0, 1, 1, 1, 2]


def test_accuracy() -> None:
    from FinalProject import evaluate

    assert abs(evaluate.accuracy(Y_TRUE, Y_PRED) - 0.8) < 1e-9


def test_confusion_matrix() -> None:
    from FinalProject import evaluate

    cm = evaluate.confusion_matrix(Y_TRUE, Y_PRED, num_classes=3)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [0, 0, 1]]
    assert cm.sum() == len(Y_TRUE)


def test_macro_f1_matches_hand_computation() -> None:
    from FinalProject import evaluate

    assert abs(evaluate.macro_f1(Y_TRUE, Y_PRED, num_classes=3) - 0.8222222222) < 1e-6


def test_per_class_report_values() -> None:
    from FinalProject import evaluate

    report = evaluate.per_class_report(Y_TRUE, Y_PRED, num_classes=3)
    assert np.allclose(report["precision"], [1.0, 2 / 3, 1.0])
    assert np.allclose(report["recall"], [0.5, 1.0, 1.0])
    assert report["support"].tolist() == [2, 2, 1]


def test_classification_metrics_bundle() -> None:
    from FinalProject import evaluate

    names = ("a", "b", "c")
    metrics = evaluate.classification_metrics(Y_TRUE, Y_PRED, num_classes=3, class_names=names)
    assert abs(metrics["accuracy"] - 0.8) < 1e-9
    assert set(metrics["per_class"]) == set(names)
    assert isinstance(metrics["confusion_matrix"], list)
    assert isinstance(evaluate.format_metrics(metrics, class_names=names), str)


def test_zero_division_is_safe() -> None:
    from FinalProject import evaluate

    # A class that is never predicted nor present must score 0, not NaN.
    report = evaluate.per_class_report([0, 0], [0, 0], num_classes=3)
    assert np.all(np.isfinite(report["f1"]))
    assert report["f1"][2] == 0.0


def test_predict_torch_shapes() -> None:
    if not HAVE_TORCH:
        print("SKIP: torch not installed")
        return
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from FinalProject import evaluate

    x = torch.randn(10, 4)
    y = torch.randint(0, 3, (10,))
    loader = DataLoader(TensorDataset(x, y), batch_size=4)
    model = torch.nn.Linear(4, 3)

    y_true, y_pred, y_prob = evaluate.predict_torch(model, loader)
    assert y_true.shape == (10,) and y_pred.shape == (10,)
    assert y_prob.shape == (10, 3)
    assert np.allclose(y_prob.sum(axis=1), 1.0, atol=1e-5)

    latency = evaluate.inference_latency(model, x, repeats=3, warmup=1)
    assert latency > 0.0


def _run_all() -> int:
    if np is None:
        print("SKIP: numpy not installed")
        return 0
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
