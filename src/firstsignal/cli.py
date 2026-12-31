"""Command line entry point: python -m firstsignal <step>"""

import argparse

import pandas as pd

from firstsignal import baselines, config, data, power
from firstsignal.evaluate import average_precision
from firstsignal.failures import failure_scores, visible_complaints, word_clusters
from firstsignal.groups import build_groups, growth


def run_data(_args) -> None:
    for name, table in data.build().items():
        print(f"{name}: {len(table):,} rows")


def load_groups() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dev and test groups. The holdout year is left alone on purpose."""
    complaints = data.load("complaints", ["odi", *data.GROUP, "received", "severe"])
    recalls = data.load("recalls", ["campaign", *data.GROUP, "reported"])
    return (
        build_groups(complaints, recalls, config.DEV_CUTOFFS),
        build_groups(complaints, recalls, config.TEST_CUTOFFS),
    )


def save(table: pd.DataFrame, name: str, **options) -> None:
    config.RESULTS.mkdir(exist_ok=True)
    table.to_csv(config.RESULTS / name, lineterminator="\n", **options)
    print(table.to_string(**options))


def run_baselines(_args) -> None:
    dev, test = load_groups()
    print(f"dev: {len(dev):,} groups, test: {len(test):,} groups")
    save(baselines.summary(test, baselines.score_all(dev, test)), "baselines.csv", index=False)


def run_power(_args) -> None:
    dev, test = load_groups()
    growth = baselines.score_all(dev, test)["complaint growth"]
    sizes = [(60, 140), config.GATE_SAMPLE]
    save(power.pass_rates(test, growth, sizes, gains=[0, 0.25, 0.5, 1.0]), "power.csv")


def load_visible(groups: pd.DataFrame) -> pd.DataFrame:
    columns = ["odi", *data.GROUP, "received", "text"]
    return visible_complaints(data.load("complaints", columns), groups)


def run_clusters(_args) -> None:
    """Dev years only: does grouping by similar words beat growth, and at what minimum size?"""
    dev, _ = load_groups()
    clusters = word_clusters(load_visible(dev))
    overall = average_precision(dev["recalled"], growth(dev["recent"], dev["before"]))
    rows = [{"method": "complaint growth", "average precision": overall}]
    for size in (3, 5, 8, 12):
        score = average_precision(dev["recalled"], failure_scores(clusters, dev, size))
        rows.append({"method": f"word clusters, min {size}", "average precision": score})
    save(pd.DataFrame(rows).round(3), "word_clusters_dev.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(prog="firstsignal", description=__doc__)
    steps = parser.add_subparsers(required=True, metavar="step")
    step = steps.add_parser("data", help="download NHTSA files and build tidy tables")
    step.set_defaults(run=run_data)
    step = steps.add_parser("baselines", help="score the rankings that need no AI")
    step.set_defaults(run=run_baselines)
    step = steps.add_parser("power", help="check the go/no-go test can detect a real gain")
    step.set_defaults(run=run_power)
    step = steps.add_parser("clusters", help="try no-AI failure grouping on the dev years")
    step.set_defaults(run=run_clusters)
    args = parser.parse_args()
    args.run(args)
