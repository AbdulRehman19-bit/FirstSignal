"""Paths and the rules of the experiment, kept in one place so they are easy to audit."""

from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"

NHTSA = "https://static.nhtsa.gov/odi/ffdd"
SOURCES = {
    "complaints": f"{NHTSA}/cmpl/FLAT_CMPL.zip",
    "recalls": f"{NHTSA}/rcl/FLAT_RCL_POST_2010.zip",
}

# A group is one make + model + model year + vehicle system, judged on a cutoff date.
# Only complaints received before the cutoff are visible.
MIN_COMPLAINTS = 8  # in the year before the cutoff
LOOKAHEAD_DAYS = 730  # a recall inside this window counts as "led to a recall"
PRIOR_RECALL_DAYS = 1095  # skip groups already recalled recently: that is old news

DEV_CUTOFFS = [date(y, 1, 1) for y in range(2016, 2020)]
TEST_CUTOFFS = [date(y, 1, 1) for y in range(2022, 2025)]
# Kept back for the final result. Nothing before the final run may read its labels.
HOLDOUT_CUTOFFS = [date(2025, 1, 1)]

# Groups that led to a recall, and groups that did not. See results/power.csv for why
# this is larger than the 60 + 140 first planned.
GATE_SAMPLE = (120, 280)

SEED = 20261231
