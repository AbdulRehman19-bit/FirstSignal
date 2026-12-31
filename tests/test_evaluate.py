import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from firstsignal.evaluate import average_precision, compare


def test_matches_scikit_learn_with_ties_and_weights():
    rng = np.random.default_rng(0)
    labels = rng.random(300) < 0.2
    scores = rng.integers(0, 12, 300)
    weights = rng.random((3, 300))
    expected = [average_precision_score(labels, scores, sample_weight=w) for w in weights]
    assert average_precision(labels, scores, weights) == pytest.approx(expected)


def make_groups(n=200, positives=60):
    recalled = np.arange(n) < positives
    return pd.DataFrame(
        {
            "recalled": recalled,
            "weight": np.where(recalled, 1.0, 7.0),
            "vehicle": [f"v{i}" for i in range(n)],
        }
    )


def test_a_method_never_beats_itself():
    groups = make_groups()
    scores = np.random.default_rng(1).random(len(groups))
    verdict = compare(groups, scores, scores, draws=200)
    assert verdict.gain == 0 and verdict.win_rate == 0 and not verdict.passed


def test_a_much_better_method_passes():
    groups = make_groups()
    noise = np.random.default_rng(2).random(len(groups))
    verdict = compare(groups, noise, noise + 2 * groups["recalled"], draws=200)
    assert verdict.candidate == pytest.approx(1) and verdict.passed
