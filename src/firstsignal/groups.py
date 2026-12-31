"""Build the groups to rank, as they would have looked on each cutoff date.

A group is one make, model, model year and vehicle system. Features use only complaints
received before the cutoff. The label is whether a recall followed within the lookahead.
"""

from collections.abc import Iterable
from datetime import date

import numpy as np
import pandas as pd

from firstsignal import config
from firstsignal.data import GROUP

DAY = pd.Timedelta(days=1)


def _recalled(recalls: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.MultiIndex:
    """Groups with a recall reported in [start, end)."""
    window = recalls[(recalls["reported"] >= start) & (recalls["reported"] < end)]
    return pd.MultiIndex.from_frame(window[GROUP].drop_duplicates())


def build_groups(
    complaints: pd.DataFrame, recalls: pd.DataFrame, cutoffs: Iterable[date]
) -> pd.DataFrame:
    tables = []
    for cutoff in map(pd.Timestamp, cutoffs):
        received = complaints["received"]
        recent = complaints[(received >= cutoff - 365 * DAY) & (received < cutoff)]
        before = complaints[(received >= cutoff - 730 * DAY) & (received < cutoff - 365 * DAY)]
        table = recent.groupby(GROUP).agg(recent=("odi", "size"), severe=("severe", "mean"))
        table = table[table["recent"] >= config.MIN_COMPLAINTS]
        table["before"] = before.groupby(GROUP).size().reindex(table.index, fill_value=0)
        old_news = _recalled(recalls, cutoff - config.PRIOR_RECALL_DAYS * DAY, cutoff)
        table = table[~table.index.isin(old_news)]
        followed = _recalled(recalls, cutoff, cutoff + config.LOOKAHEAD_DAYS * DAY)
        table["recalled"] = table.index.isin(followed)
        tables.append(table.reset_index().assign(cutoff=cutoff))
    groups = pd.concat(tables, ignore_index=True)
    # "other" never matches a recall in a meaningful way.
    groups = groups[groups["system"] != "other"]
    # One recall often covers several model years, so those groups are not independent.
    groups["vehicle"] = groups["make"] + " " + groups["model"]
    return groups.reset_index(drop=True)


def growth(recent: pd.Series, before: pd.Series) -> pd.Series:
    """Year-on-year growth, smoothed so tiny counts cannot look explosive."""
    return np.log((recent + 1) / (before + 1))


def sample_groups(groups: pd.DataFrame, positives: int, negatives: int, seed: int) -> pd.DataFrame:
    """Draw a fixed-size sample by a fixed rule, with weights that restore the true recall rate."""
    parts = []
    for recalled, size in ((True, positives), (False, negatives)):
        pool = groups[groups["recalled"] == recalled]
        size = min(size, len(pool))
        parts.append(pool.sample(size, random_state=seed).assign(weight=len(pool) / size))
    return pd.concat(parts).sort_index()
