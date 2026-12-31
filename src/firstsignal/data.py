"""Download NHTSA's public files and turn them into two tidy tables."""

import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from firstsignal import config
from firstsignal.components import system_of

# Zero-based positions from NHTSA's data dictionaries (CMPL.txt and RCL.txt).
COMPLAINT_FIELDS = {
    1: "odi",
    3: "make",
    4: "model",
    5: "year",
    6: "crash",
    8: "fire",
    9: "injured",
    11: "component",
    16: "received",
    19: "text",
}
RECALL_FIELDS = {
    1: "campaign",
    2: "make",
    3: "model",
    4: "year",
    6: "component",
    10: "kind",
    13: "influenced_by",
    15: "reported",
    19: "defect",
}
GROUP = ["make", "model", "year", "system"]


def download(name: str) -> Path:
    url = config.SOURCES[name]
    path = config.RAW / url.rsplit("/", 1)[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
        part.rename(path)
    return path


def _read(path: Path, fields: dict[int, str], date_field: str, since: str) -> pd.DataFrame:
    """Read a tab-separated file inside a zip, keeping only recent rows with a real vehicle."""
    parts = []
    with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as handle:
        reader = pd.read_csv(
            handle,
            sep="\t",
            header=None,
            usecols=list(fields),
            dtype=str,
            encoding="latin-1",
            quoting=3,
            keep_default_na=False,
            chunksize=200_000,
            on_bad_lines="error",
        )
        for chunk in reader:
            chunk = chunk.rename(columns=fields)
            real = chunk["year"].str.fullmatch(r"(19|20)\d\d") & (chunk[date_field] >= since)
            parts.append(chunk[real])
    table = pd.concat(parts, ignore_index=True)
    table[date_field] = pd.to_datetime(table[date_field], format="%Y%m%d", errors="coerce")
    table = table.dropna(subset=[date_field])
    for column in ("make", "model"):
        table[column] = table[column].str.strip().str.upper()
    table["year"] = table["year"].astype(int)
    table["system"] = table["component"].map({c: system_of(c) for c in table["component"].unique()})
    return table


def tidy_complaints(path: Path, since: str = "20140101") -> pd.DataFrame:
    """One row per complaint per vehicle system.

    A complaint naming three parts of one system would otherwise be counted three times.
    """
    table = _read(path, COMPLAINT_FIELDS, "received", since)
    table["severe"] = (
        (table["crash"] == "Y")
        | (table["fire"] == "Y")
        | (pd.to_numeric(table["injured"], errors="coerce").fillna(0) > 0)
    )
    table = table.drop_duplicates(["odi", *GROUP])
    columns = ["odi", *GROUP, "received", "severe", "component", "text"]
    return table[columns].reset_index(drop=True)


def tidy_recalls(path: Path, since: str = "20120101") -> pd.DataFrame:
    """One row per vehicle recall per make, model, year and system."""
    table = _read(path, RECALL_FIELDS, "reported", since)
    table = table[table["kind"] == "V"].drop_duplicates(["campaign", *GROUP])
    columns = ["campaign", *GROUP, "reported", "influenced_by", "component", "defect"]
    return table[columns].reset_index(drop=True)


def build() -> dict[str, pd.DataFrame]:
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    tables = {
        "complaints": tidy_complaints(download("complaints")),
        "recalls": tidy_recalls(download("recalls")),
    }
    for name, table in tables.items():
        table.to_parquet(config.PROCESSED / f"{name}.parquet", index=False)
    return tables


def load(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    path = config.PROCESSED / f"{name}.parquet"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run: python -m firstsignal data")
    return pd.read_parquet(path, columns=columns)
