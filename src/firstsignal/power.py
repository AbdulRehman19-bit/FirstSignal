"""Can the go/no-go test tell a real improvement from luck at a given sample size?

Repeatedly draws test-sized samples from all test groups and counts how often the gate
passes, for a method no better than growth and for methods that are truly better.
"""

import numpy as np
import pandas as pd

from firstsignal import config
from firstsignal.evaluate import average_precision, compare
from firstsignal.groups import sample_groups


def improved_score(groups: pd.DataFrame, base: np.ndarray, gain: float) -> np.ndarray:
    """Growth plus just enough true signal to raise average precision by `gain`."""
    labels = groups["recalled"].to_numpy()
    target = average_precision(labels, base) * (1 + gain)
    noise = np.random.default_rng(config.SEED).normal(0, base.std(), len(base))
    low, high = 0.0, 20.0
    for _ in range(40):
        middle = (low + high) / 2
        reached = average_precision(labels, base + noise + middle * labels)
        low, high = (middle, high) if reached < target else (low, middle)
    return base + noise + high * labels


def pass_rates(
    groups: pd.DataFrame,
    base: np.ndarray,
    sizes: list[tuple[int, int]],
    gains: list[float],
    repeats: int = 150,
) -> pd.DataFrame:
    rows = []
    for gain in gains:
        scored = groups.assign(base=base, candidate=improved_score(groups, base, gain))
        for positives, negatives in sizes:
            passed = []
            for seed in range(repeats):
                sample = sample_groups(scored, positives, negatives, seed)
                passed.append(compare(sample, sample["base"], sample["candidate"], 300).passed)
            rows.append(
                {
                    "true gain": f"{gain:+.0%}",
                    "sample": f"{positives} + {negatives}",
                    "gate passes": np.mean(passed),
                }
            )
    table = pd.DataFrame(rows)
    order = {"index": table["true gain"].unique(), "columns": table["sample"].unique()}
    return table.pivot(index="true gain", columns="sample", values="gate passes").loc[
        order["index"], order["columns"]
    ]
