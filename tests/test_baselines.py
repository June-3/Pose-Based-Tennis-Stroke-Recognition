"""Tests for the baseline models (summary features, random guessing, forest).

The numpy parts run anywhere; the Random Forest check is skipped if scikit-learn
is not importable.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    from sklearn.ensemble import RandomForestClassifier  # noqa: F401

    HAVE_SKLEARN = True
except Exception:  # noqa: BLE001 - a broken install counts as unavailable
    HAVE_SKLEARN = False


def test_summary_features_shape_and_values() -> None:
    from FinalProject import config
    from FinalProject.models import baselines

    # A constant sequence: std and velocity must be zero, mean/min/max equal it.
    seq = np.full((30, config.POSE.feature_dim), 2.0, dtype=np.float32)
    vector = baselines.summary_features(seq)
    assert vector.shape == (baselines.SUMMARY_DIM,)
    assert vector.dtype == np.float32

    d = config.POSE.feature_dim
    mean, std, mn, mx, vel = (vector[i * d : (i + 1) * d] for i in range(5))
    assert np.allclose(mean, 2.0) and np.allclose(mn, 2.0) and np.allclose(mx, 2.0)
    assert np.allclose(std, 0.0) and np.allclose(vel, 0.0)


def test_random_baseline_is_valid_and_reproducible() -> None:
    from FinalProject import config
    from FinalProject.models import baselines

    a = baselines.RandomBaseline(seed=config.SEED).fit()
    b = baselines.RandomBaseline(seed=config.SEED).fit()
    preds = a.predict(500)

    assert preds.shape == (500,)
    assert preds.min() >= 0 and preds.max() <= config.NUM_CLASSES - 1
    assert np.array_equal(preds, b.predict(500)), "same seed must give the same predictions"
    assert abs(a.expected_accuracy - 1.0 / config.NUM_CLASSES) < 1e-9
    assert baselines.RandomBaseline().predict_proba(3).shape == (3, config.NUM_CLASSES)


def test_build_pose_dataset_from_cache() -> None:
    from FinalProject import config
    from FinalProject.data import pose_features
    from FinalProject.data.thetis import ClipRecord
    from FinalProject.models import baselines

    records = [
        ClipRecord(clip_id="p1_backhand_s1", player=1, class_name="backhand", rel_path="x"),
        ClipRecord(clip_id="p2_smash_s1", player=2, class_name="smash", rel_path="y"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for i, record in enumerate(records):
            seq = pose_features.PoseSequence(
                features=np.random.default_rng(i).standard_normal((45, config.POSE.feature_dim)).astype(np.float32),
                valid=np.ones(45, dtype=bool),
                source_frames=45,
            )
            pose_features.save_sequence(seq, record.clip_id, cache_root=tmp)

        X, y = baselines.build_pose_dataset(records, cache_root=tmp)
        assert X.shape == (2, baselines.SUMMARY_DIM)
        assert list(y) == [config.CLASS_TO_IDX["backhand"], config.CLASS_TO_IDX["smash"]]


def test_random_forest_fits_and_predicts() -> None:
    if not HAVE_SKLEARN:
        print("SKIP: scikit-learn not available")
        return
    from FinalProject import config
    from FinalProject.models import baselines

    rng = np.random.default_rng(0)
    # Two linearly separable blobs -> an easy, deterministic classification.
    X = np.vstack([rng.normal(-3, 0.3, (20, 4)), rng.normal(3, 0.3, (20, 4))]).astype(np.float32)
    y = np.array([0] * 20 + [1] * 20)

    forest = baselines.make_random_forest(n_estimators=25, seed=config.SEED)
    forest.fit(X, y)
    preds = forest.predict(X)
    assert preds.shape == (40,)
    assert (preds == y).mean() > 0.9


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
