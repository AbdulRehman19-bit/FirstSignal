import zipfile

import pytest

from firstsignal.components import system_of
from firstsignal.data import tidy_complaints, tidy_recalls


def write_zip(path, rows):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("flat.txt", "\r\n".join("\t".join(r) for r in rows).encode("latin-1"))
    return path


def complaint(odi="1", year="2020", component="VISIBILITY:WIPER", received="20200105", **extra):
    row = [""] * 51
    row[1], row[3], row[4], row[5] = odi, "Hyundai ", "PALISADE", year
    row[6], row[8], row[9] = extra.get("crash", "N"), "N", extra.get("injured", "0")
    row[11], row[16], row[19] = component, received, extra.get("text", 'Wiper "stopped"')
    return row


def recall(kind="V", component="VISIBILITY/WIPER", reported="20210101"):
    row = [""] * 29
    row[1], row[2], row[3], row[4] = "21V001000", "HYUNDAI", "PALISADE", "2020"
    row[6], row[10], row[13], row[15], row[19] = component, kind, "MFR", reported, "Motor fails"
    return row


def test_one_row_per_complaint_and_system(tmp_path):
    rows = [
        complaint(component="VISIBILITY:WIPER"),
        complaint(component="VISIBILITY:GLASS"),
        complaint(component="STEERING"),
    ]
    table = tidy_complaints(write_zip(tmp_path / "c.zip", rows))
    assert sorted(table["system"]) == ["steering", "visibility"]


def test_unknown_years_and_old_complaints_are_dropped(tmp_path):
    rows = [complaint("1"), complaint("2", year="9999"), complaint("3", received="20090101")]
    assert list(tidy_complaints(write_zip(tmp_path / "c.zip", rows))["odi"]) == ["1"]


def test_quotes_and_names_survive_parsing(tmp_path):
    row = tidy_complaints(write_zip(tmp_path / "c.zip", [complaint(injured="2")])).iloc[0]
    assert (row["make"], row["text"], bool(row["severe"])) == ("HYUNDAI", 'Wiper "stopped"', True)


def test_only_vehicle_recalls_are_kept(tmp_path):
    table = tidy_recalls(write_zip(tmp_path / "r.zip", [recall(), recall(kind="T")]))
    assert len(table) == 1 and table.iloc[0]["system"] == "visibility"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("SERVICE BRAKES, HYDRAULIC:PEDAL", "SERVICE BRAKES"),
        ("FUEL SYSTEM, GASOLINE:TANK", "FUEL/PROPULSION SYSTEM"),
        ("VISIBILITY:WIPER", "VISIBILITY/WIPER"),
    ],
)
def test_renamed_components_share_a_system(old, new):
    assert system_of(old) == system_of(new) != "other"
