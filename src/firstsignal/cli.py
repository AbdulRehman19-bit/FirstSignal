"""Command line entry point: python -m firstsignal <step>"""

import argparse

from firstsignal import data


def run_data(_args) -> None:
    for name, table in data.build().items():
        print(f"{name}: {len(table):,} rows")


def main() -> None:
    parser = argparse.ArgumentParser(prog="firstsignal", description=__doc__)
    steps = parser.add_subparsers(required=True, metavar="step")
    step = steps.add_parser("data", help="download NHTSA files and build tidy tables")
    step.set_defaults(run=run_data)
    args = parser.parse_args()
    args.run(args)
