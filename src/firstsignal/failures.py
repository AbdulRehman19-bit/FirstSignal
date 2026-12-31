"""Split each group's complaints into separate failures and measure growth per failure.

Counting a whole group mixes cracked windshields with dead wiper motors. Here each failure
gets its own growth, and a group scores as high as its fastest-growing failure.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

from firstsignal.data import GROUP
from firstsignal.groups import DAY, growth

# A failure needs this many complaints in the last year to raise an alert.
# On the dev years results barely move between 3 and 12 (results/word_clusters_dev.csv), so
# this stays at the round number picked first. It was never tuned on the test years.
MIN_FAILURE = 5


def visible_complaints(complaints: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Every complaint each group could show at its cutoff, over the two years before it.

    `group` is the row label in `groups`. `recent` marks the final year.
    """
    keys = groups[[*GROUP, "cutoff"]].reset_index(names="group")
    table = complaints.merge(keys, on=GROUP)
    age = table["cutoff"] - table["received"]
    table = table[(age > 0 * DAY) & (age <= 730 * DAY)]
    return table.assign(recent=age <= 365 * DAY).reset_index(drop=True)


def failure_scores(
    assigned: pd.DataFrame, groups: pd.DataFrame, min_failure: int = MIN_FAILURE
) -> np.ndarray:
    """Score each group by its fastest-growing failure that is large enough to trust.

    `assigned` has one row per complaint: group, failure, recent. Groups where no failure is
    large enough rank below all others, ordered by their overall growth.
    """
    counts = assigned.groupby(["group", "failure"])["recent"].agg(["sum", "size"])
    counts["growth"] = growth(counts["sum"], counts["size"] - counts["sum"])
    best = counts[counts["sum"] >= min_failure].groupby("group")["growth"].max()
    overall = growth(groups["recent"], groups["before"])
    floor = min(best.min(), overall.min()) - overall.max() - 1 if len(best) else 0
    return best.reindex(groups.index).fillna(overall + floor).to_numpy()


def _cluster(block, distance: float) -> np.ndarray:
    similarity = (block @ block.T).toarray()
    return AgglomerativeClustering(
        n_clusters=None, distance_threshold=distance, metric="precomputed", linkage="average"
    ).fit_predict(np.clip(1 - similarity, 0, None))


def word_clusters(visible: pd.DataFrame, distance: float = 0.9) -> pd.DataFrame:
    """The no-AI rival: group complaints that use similar words."""
    vectors = TfidfVectorizer(
        stop_words="english", min_df=5, max_df=0.3, max_features=20_000, sublinear_tf=True
    ).fit_transform(visible["text"].str.lower())
    labels = np.zeros(len(visible), dtype=int)
    blocks = [rows for rows in visible.groupby("group").indices.values() if len(rows) > 1]
    jobs = (delayed(_cluster)(vectors[rows], distance) for rows in blocks)
    for rows, found in zip(blocks, Parallel(n_jobs=4, batch_size=64)(jobs), strict=True):
        labels[rows] = found
    return visible[["group", "recent"]].assign(failure=labels)
