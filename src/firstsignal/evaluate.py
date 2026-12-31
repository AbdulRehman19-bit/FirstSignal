"""Score rankings and decide the go/no-go test."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from firstsignal import config

# Fixed before any AI result was seen. Do not tune these to a result.
MIN_GAIN = 0.25  # average precision at least 25% above complaint growth
MIN_WIN_RATE = 0.90  # and ahead in at least 90% of resamples


def average_precision(labels, scores, weights=None) -> np.ndarray:
    """Weighted average precision, for one weight vector or a matrix with one per row.

    Tied scores share the precision at the end of the tie, so row order cannot matter.
    """
    labels = np.asarray(labels, dtype=float)
    scores = np.asarray(scores, dtype=float)
    weights = np.ones((1, len(labels))) if weights is None else np.atleast_2d(weights)
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    tie_end = np.searchsorted(-ranked, -ranked, side="right") - 1
    seen = weights[:, order]
    hits = seen * labels[order]
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = hits.cumsum(axis=1)[:, tie_end] / seen.cumsum(axis=1)[:, tie_end]
        result = np.nansum(hits * precision, axis=1) / hits.sum(axis=1)
    return result if len(result) > 1 else result[0]


def resample_weights(groups: pd.DataFrame, draws: int, seed: int) -> np.ndarray:
    """Bootstrap whole vehicles, because one recall can cover several model years."""
    codes, vehicles = pd.factorize(groups["vehicle"])
    size = len(vehicles)
    picks = np.random.default_rng(seed).integers(0, size, (draws, size))
    counts = np.stack([np.bincount(row, minlength=size) for row in picks])
    return counts[:, codes] * groups["weight"].to_numpy()


@dataclass(frozen=True)
class Verdict:
    baseline: float
    candidate: float
    gain: float
    gain_low: float
    gain_high: float
    win_rate: float
    passed: bool


def compare(groups: pd.DataFrame, baseline, candidate, draws: int = 2000) -> Verdict:
    """Is the candidate ranking clearly better than the baseline on the same groups?"""
    labels = groups["recalled"].to_numpy()
    weights = groups["weight"].to_numpy()
    base = float(average_precision(labels, baseline, weights))
    cand = float(average_precision(labels, candidate, weights))
    resampled = resample_weights(groups, draws, config.SEED)
    base_draws = average_precision(labels, baseline, resampled)
    cand_draws = average_precision(labels, candidate, resampled)
    low, high = np.nanpercentile(cand_draws / base_draws - 1, [2.5, 97.5])
    gain = cand / base - 1
    win_rate = float(np.mean(cand_draws > base_draws))
    passed = gain >= MIN_GAIN and win_rate >= MIN_WIN_RATE
    return Verdict(base, cand, gain, float(low), float(high), win_rate, passed)
