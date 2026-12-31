from datetime import date

import pandas as pd
import pytest

from firstsignal.groups import build_groups, growth, sample_groups

CUTOFF = date(2022, 1, 1)
KEY = {"make": "KIA", "model": "TELLURIDE", "year": 2020, "system": "lighting"}


def complaints(days):
    rows = [
        {**KEY, "odi": str(i), "received": pd.Timestamp(d), "severe": False}
        for i, d in enumerate(days)
    ]
    return pd.DataFrame(rows)


def recalls(*days):
    rows = [{**KEY, "campaign": d, "reported": pd.Timestamp(d)} for d in days]
    return pd.DataFrame(rows, columns=["campaign", *KEY, "reported"]).astype(
        {"reported": "datetime64[ns]"}
    )


def test_complaints_on_or_after_the_cutoff_are_invisible():
    seen = ["2021-12-31"] * 8
    base = build_groups(complaints(seen), recalls(), [CUTOFF])
    later = build_groups(complaints(seen + ["2022-01-01"] * 50), recalls(), [CUTOFF])
    assert base["recent"].tolist() == later["recent"].tolist() == [8]


def test_small_groups_are_skipped():
    assert build_groups(complaints(["2021-06-01"] * 7), recalls(), [CUTOFF]).empty


@pytest.mark.parametrize(
    ("day", "expected"),
    [("2022-01-01", [True]), ("2023-12-31", [True]), ("2024-01-01", [False])],
)
def test_label_covers_exactly_the_lookahead(day, expected):
    groups = build_groups(complaints(["2021-06-01"] * 8), recalls(day), [CUTOFF])
    assert groups["recalled"].tolist() == expected


def test_recently_recalled_groups_are_skipped():
    groups = build_groups(complaints(["2021-06-01"] * 8), recalls("2021-12-31"), [CUTOFF])
    assert groups.empty


def test_growth_is_smoothed():
    values = growth(pd.Series([8, 80]), pd.Series([8, 8]))
    assert values[0] == 0 and values[1] == pytest.approx(2.197, abs=1e-3)


def test_sample_weights_restore_the_true_rate():
    groups = pd.DataFrame({"recalled": [True] * 60 + [False] * 940})
    sample = sample_groups(groups, 30, 70, seed=1)
    rate = sample.loc[sample["recalled"], "weight"].sum() / sample["weight"].sum()
    assert len(sample) == 100 and rate == pytest.approx(0.06)
