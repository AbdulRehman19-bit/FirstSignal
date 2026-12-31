import pandas as pd
import pytest

from firstsignal.failures import failure_scores, visible_complaints, word_clusters

KEY = {"make": "KIA", "model": "TELLURIDE", "year": 2020, "system": "lighting"}


def test_only_the_two_years_before_the_cutoff_are_visible():
    days = ["2019-12-31", "2020-01-02", "2020-12-31", "2021-01-01", "2021-12-31", "2022-01-01"]
    complaints = pd.DataFrame([{**KEY, "odi": d, "received": pd.Timestamp(d)} for d in days])
    groups = pd.DataFrame([{**KEY, "cutoff": pd.Timestamp("2022-01-01")}], index=[7])
    seen = visible_complaints(complaints, groups)
    assert dict(zip(seen["odi"], seen["recent"], strict=True)) == {
        "2020-01-02": False,
        "2020-12-31": False,
        "2021-01-01": True,
        "2021-12-31": True,
    }
    assert set(seen["group"]) == {7}


def assigned(group, failure, recent, before):
    rows = [{"group": group, "failure": failure, "recent": r} for r in [True] * recent]
    return rows + [{"group": group, "failure": failure, "recent": False}] * before


def test_one_growing_failure_is_not_hidden_by_steady_ones():
    rows = assigned(0, "steady", 40, 40) + assigned(0, "new", 9, 0) + assigned(1, "steady", 49, 40)
    groups = pd.DataFrame({"recent": [49, 49], "before": [40, 40]})
    scores = failure_scores(pd.DataFrame(rows), groups)
    assert scores[0] == pytest.approx(2.303, abs=1e-3) and scores[0] > scores[1]


def test_groups_without_a_large_failure_rank_last():
    rows = assigned(0, "a", 2, 0) + assigned(1, "b", 6, 30)
    groups = pd.DataFrame({"recent": [8, 8], "before": [0, 30]})
    scores = failure_scores(pd.DataFrame(rows), groups)
    assert scores[0] < scores[1]


def test_word_clusters_separate_different_failures():
    texts = ["wiper motor stopped in rain"] * 6 + ["windshield cracked without impact"] * 6
    visible = pd.DataFrame({"group": 0, "recent": True, "text": texts})
    # min_df and max_df need a wider vocabulary than one group provides
    filler = pd.DataFrame({"group": 1, "recent": True, "text": ["transmission slips"] * 40})
    labels = word_clusters(pd.concat([visible, filler], ignore_index=True))["failure"]
    assert labels[:6].nunique() == labels[6:12].nunique() == 1 and labels[0] != labels[6]
