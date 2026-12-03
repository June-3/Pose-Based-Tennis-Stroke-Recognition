"""Baselines for StrokeSense: random guessing and a Random Forest.

Two reference points the deep models must beat (evaluation plan):

* **Random guessing** -- 1/12 = 8.3% accuracy, the floor any classifier must clear.
* **Random Forest on pose summary statistics** -- a classical model that throws
  away the temporal order and feeds hand-crafted per-feature statistics to a
  forest.  If the BiLSTM cannot beat this, the sequence modelling is not adding
  anything.

:func:`summary_features` and :func:`build_pose_dataset` are pure numpy and
unit-tested; scikit-learn is imported lazily in :func:`make_random_forest` so
this module (and the random baseline) work without it.
"""

import numpy as np

from FinalProject import config


def summary_features(sequence):
    """Collapse a variable-length pose sequence into a fixed summary vector.

    The temporal order is deliberately discarded: for each of the 99 landmark
    features we keep its mean, std, min, max and mean absolute frame-to-frame
    velocity.  This is what makes the Random Forest a *non-temporal* baseline.

    args:
        sequence: float array of shape ``(T, 99)``
    outputs:
        a float32 vector of shape ``(99 * 5,)``
    """
    seq = np.asarray(sequence, dtype=np.float32)
    mean = seq.mean(axis=0)
    std = seq.std(axis=0)
    minimum = seq.min(axis=0)
    maximum = seq.max(axis=0)
    velocity = np.abs(np.diff(seq, axis=0)).mean(axis=0) if seq.shape[0] > 1 else np.zeros(seq.shape[1], np.float32)
    return np.concatenate([mean, std, minimum, maximum, velocity]).astype(np.float32)


#: Width of the vector returned by :func:`summary_features`.
SUMMARY_DIM = config.POSE.feature_dim * 5


def build_pose_dataset(records, cache_root=config.CACHE_DIR):
    """Turn cached pose sequences into a ``(X, y)`` matrix for scikit-learn.

    args:
        records: clips from ``thetis.read_manifest`` (filter to a split first)
        cache_root: root of the pose feature cache
    outputs:
        ``(X, y)`` with ``X`` of shape ``(len(records), SUMMARY_DIM)`` float32
        and ``y`` of shape ``(len(records),)`` int
    """
    from FinalProject.data import pose_features

    features = np.empty((len(records), SUMMARY_DIM), dtype=np.float32)
    labels = np.empty(len(records), dtype=np.int64)
    for index, record in enumerate(records):
        sequence = pose_features.load_sequence(pose_features.cache_path(record.clip_id, cache_root))
        features[index] = summary_features(sequence.features)
        labels[index] = record.label
    return features, labels


class RandomBaseline:
    """Uniform random classifier: the 8.3% accuracy floor.

    With ``stratified=True`` it samples according to the training-set class
    frequencies instead of uniformly, which is the fairer random baseline when
    classes are imbalanced (THETIS is balanced, so the two coincide).
    """

    def __init__(self, num_classes=config.NUM_CLASSES, seed=config.SEED, stratified=False):
        self.num_classes = num_classes
        self.seed = seed
        self.stratified = stratified
        self._priors = np.full(num_classes, 1.0 / num_classes)
        self._rng = np.random.default_rng(seed)

    def fit(self, y=None):
        """Optionally learn class priors from labels; reset the RNG."""
        self._rng = np.random.default_rng(self.seed)
        if self.stratified and y is not None:
            counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=self.num_classes).astype(float)
            total = counts.sum()
            self._priors = counts / total if total else self._priors
        return self

    def predict(self, X):
        """Return one random label per row of ``X`` (``X`` may be an int count)."""
        n = int(X) if np.isscalar(X) else len(X)
        return self._rng.choice(self.num_classes, size=n, p=self._priors)

    def predict_proba(self, X):
        """Return the (constant) class-probability rows."""
        n = int(X) if np.isscalar(X) else len(X)
        return np.tile(self._priors, (n, 1))

    @property
    def expected_accuracy(self):
        """Chance accuracy under the priors (uniform -> 1/num_classes)."""
        return float(np.sum(self._priors**2)) if self.stratified else 1.0 / self.num_classes


def make_random_forest(n_estimators=300, max_depth=None, seed=config.SEED, **kwargs):
    """Build a scikit-learn Random Forest with the project seed.

    args:
        n_estimators: number of trees
        max_depth: max tree depth (``None`` = grow until pure)
        seed: random state for reproducibility
        kwargs: forwarded to ``RandomForestClassifier``
    outputs:
        an unfitted ``sklearn.ensemble.RandomForestClassifier``
    """
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=seed,
        n_jobs=-1,
        class_weight="balanced",
        **kwargs,
    )
