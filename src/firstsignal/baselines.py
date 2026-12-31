"""Rankings that need no AI. FirstSignal has to beat the best of these."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from firstsignal.evaluate import average_precision
from firstsignal.groups import growth


def features(groups: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "volume": np.log(groups["recent"]),
            "growth": growth(groups["recent"], groups["before"]),
            "severe": groups["severe"],
            "age": groups["cutoff"].dt.year - groups["year"],
        }
    )


def score_all(dev: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Score every test group with each baseline. Only the dev years are used to fit."""
    train, unseen = features(dev), features(test)
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
    model.fit(train, dev["recalled"])
    return {
        "complaint count": unseen["volume"].to_numpy(),
        "complaint growth": unseen["growth"].to_numpy(),
        "numeric model": model.predict_proba(unseen)[:, 1],
    }


def summary(test: pd.DataFrame, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    labels = test["recalled"].to_numpy()
    rows = [{"method": "chance", "average precision": labels.mean(), "top 100": labels.mean()}]
    for method, values in scores.items():
        top = np.argsort(-values, kind="stable")[:100]
        rows.append(
            {
                "method": method,
                "average precision": average_precision(labels, values),
                "top 100": labels[top].mean(),
            }
        )
    return pd.DataFrame(rows).round(3)
