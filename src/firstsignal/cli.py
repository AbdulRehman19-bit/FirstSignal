"""Command line entry point: python -m firstsignal <step>"""

import argparse
import json
import os
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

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


def connect() -> genai.Client:
    load_dotenv(config.ROOT / ".env")
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("No GEMINI_API_KEY found. Add it to .env, see .env.example.")
    retry = types.HttpRetryOptions(
        attempts=5, initial_delay=10, max_delay=60, http_status_codes=[429, 500, 502, 503, 504]
    )
    options = types.HttpOptions(timeout=300_000, retry_options=retry)
    return genai.Client(api_key=key, http_options=options)


def send(requests: dict[int, dict], path: Path) -> None:
    """Read groups and save each answer at once, so a stopped run can be picked up again."""
    failed = []
    with path.open("a", encoding="utf-8", newline="\n") as file:
        try:
            for done, row in enumerate(reading.read_all(connect(), requests), 1):
                if "error" in row:
                    failed.append(row)
                else:
                    file.write(json.dumps(row) + "\n")
                    file.flush()
                if done % 25 == 0 or done == len(requests):
                    print(f"{done}/{len(requests)}, {len(failed)} failed", flush=True)
        except errors.ClientError as error:
            if reading.is_daily_limit(error):
                raise SystemExit(
                    "Today's free limit is used up. Answers so far are saved. "
                    "Run the same command again tomorrow."
                ) from None
            raise SystemExit(f"Gemini refused the request: {error.message}") from None
        finally:
            for reason, count in Counter(row["error"] for row in failed).most_common():
                print(f"{count} failed: {reason}", flush=True)
    if failed:
        print("Run the same command again to retry only the failed groups.")


def run_pilot() -> None:
    """Try the model on a few dev groups. Never touches the go/no-go sample."""
    dev, _ = load_groups()
    groups = dev.sample(14, random_state=config.SEED)
    prepared = reading.prepare(load_visible(groups), groups)
    path = config.PROCESSED / "pilot.jsonl"
    done = reading.load_readings(path)
    todo = {g: r for g, r in reading.build_requests(prepared, groups).items() if g not in done}
    if todo:
        send(todo, path)
    readings = reading.load_readings(path)
    prepared = prepared[prepared["group"].isin(list(readings))]
    for group, rows in prepared.groupby("group"):
        print(f"\n{groups.loc[group, 'vehicle']}, {groups.loc[group, 'system']}: {len(rows)}")
        for failure in readings[group]["reading"]["failures"]:
            print(
                f"  {len(failure['complaint_ids']):>3}  {failure['name']} | {failure['quote'][:80]}"
            )
    if len(prepared):
        print("\nReading checks:", reading.assign(prepared, readings)[1])


def run_read(args) -> None:
    if args.pilot:
        return run_pilot()
    sample = load_gate()
    prepared = load_prepared(sample)
    missing = sample.index.difference(list(reading.load_readings(READINGS)))
    requests = reading.build_requests(prepared[prepared["group"].isin(missing)], sample)
    if not requests:
        print("Every group has been read. Next: python -m firstsignal gate")
        return
    minutes = len(requests) * reading.SECONDS_BETWEEN / 60
    print(f"{len(requests)} groups to read with {reading.MODEL}, at least {minutes:.0f} minutes")
    if args.send:
        send(requests, READINGS)
    else:
        print("Nothing sent. Add --send to start.")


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
        candidates["AI reading"] = failure_scores(assigned, sample)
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
    step = steps.add_parser("read", help="have the AI read the go/no-go sample")
    choice = step.add_mutually_exclusive_group()
    choice.add_argument("--send", action="store_true", help="read every group")
    choice.add_argument("--pilot", action="store_true", help="try 14 dev groups")
    step.set_defaults(run=run_read)
    step = steps.add_parser("gate", help="run the go/no-go test")
    step.set_defaults(run=run_gate)
    args = parser.parse_args()
    args.run(args)
