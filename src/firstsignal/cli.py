"""Command line entry point: python -m firstsignal <step>"""

import argparse
import json
from dataclasses import asdict

import anthropic
import pandas as pd

from firstsignal import baselines, config, data, power, reading
from firstsignal.evaluate import average_precision, compare
from firstsignal.failures import failure_scores, visible_complaints, word_clusters
from firstsignal.groups import build_groups, growth, sample_groups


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


READINGS = config.PROCESSED / "readings.jsonl"
BATCHES = config.PROCESSED / "batches.txt"
PREPARED = config.PROCESSED / "gate_complaints.parquet"


def load_gate() -> pd.DataFrame:
    """The go/no-go sample with its baseline scores, frozen the first time it is drawn.

    NHTSA updates its files daily. Without freezing, a fresh download could change the sample
    after the AI had already read the old one.
    """
    path = config.RESULTS / "gate_sample.csv"
    if not path.exists():
        dev, test = load_groups()
        scored = test.assign(**baselines.score_all(dev, test))
        config.RESULTS.mkdir(exist_ok=True)
        sample = sample_groups(scored, *config.GATE_SAMPLE, config.SEED)
        sample.to_csv(path, index_label="group", lineterminator="\n")
    return pd.read_csv(path, index_col="group", parse_dates=["cutoff"])


def load_prepared(sample: pd.DataFrame) -> pd.DataFrame:
    """The exact complaints and ids sent to the AI, frozen for the same reason."""
    if not PREPARED.exists():
        reading.prepare(load_visible(sample), sample).to_parquet(PREPARED, index=False)
    return pd.read_parquet(PREPARED)


def run_read(args) -> None:
    sample = load_gate()
    if args.collect:
        return collect(sample)
    prepared = load_prepared(sample)
    missing = sample.index.difference(list(reading.load_readings(READINGS)))
    requests = reading.build_requests(prepared[prepared["group"].isin(missing)], sample)
    if not requests:
        print("Every group has been read. Next: python -m firstsignal gate")
        return
    tokens, dollars = reading.estimate_cost(requests)
    print(f"{len(requests)} groups, {len(prepared):,} complaints, about {tokens:,} input tokens")
    print(f"Rough cost with {reading.MODEL} at batch prices: ${dollars:.2f}")
    if not args.send:
        print("Nothing sent. Add --send to start.")
        return
    batch = anthropic.Anthropic().messages.batches.create(requests=requests)
    with BATCHES.open("a") as file:
        file.write(batch.id + "\n")
    print(f"Sent as {batch.id}. Collect later with: python -m firstsignal read --collect")


def collect(sample: pd.DataFrame) -> None:
    if not BATCHES.exists():
        raise SystemExit("No batch has been sent yet.")
    client = anthropic.Anthropic()
    readings = reading.load_readings(READINGS)
    for batch_id in BATCHES.read_text().split():
        status = client.messages.batches.retrieve(batch_id).processing_status
        if status != "ended":
            print(f"{batch_id} is still {status}. Try again later.")
            continue
        for row in reading.successes(client, batch_id):
            readings.setdefault(row["group"], row)
    with READINGS.open("w", encoding="utf-8", newline="\n") as file:
        file.writelines(json.dumps(row) + "\n" for row in readings.values())
    missing = len(sample.index.difference(list(readings)))
    print(f"{len(readings)} groups read, {missing} missing. Use --send again for any missing.")


def run_gate(_args) -> None:
    sample = load_gate()
    visible = load_visible(sample)
    candidates = {
        "complaint count": sample["complaint count"],
        "numeric model": sample["numeric model"],
        "word clusters": failure_scores(word_clusters(visible), sample),
    }
    readings = reading.load_readings(READINGS)
    missing = sample.index.difference(list(readings))
    if missing.empty:
        assigned, checks = reading.assign(load_prepared(sample), readings)
        candidates["Claude reading"] = failure_scores(assigned, sample)
        print("Reading checks:", checks)
    base = sample["complaint growth"]
    rows = [
        {"method": name, **asdict(compare(sample, base, scores))}
        for name, scores in candidates.items()
    ]
    save(pd.DataFrame(rows).round(3), "gate.csv", index=False)
    if len(missing):
        print(f"\nNo verdict yet: {len(missing)} of {len(sample)} groups have not been read by AI.")
    else:
        print("\nVerdict:", "GO" if rows[-1]["passed"] else "NO-GO")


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
    step = steps.add_parser("read", help="have Claude read the go/no-go sample (costs money)")
    choice = step.add_mutually_exclusive_group()
    choice.add_argument("--send", action="store_true", help="send the batch")
    choice.add_argument("--collect", action="store_true", help="fetch finished answers")
    step.set_defaults(run=run_read)
    step = steps.add_parser("gate", help="run the go/no-go test")
    step.set_defaults(run=run_gate)
    args = parser.parse_args()
    args.run(args)
