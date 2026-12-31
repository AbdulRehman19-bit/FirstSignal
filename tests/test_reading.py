import json
from types import SimpleNamespace as NS

import pandas as pd

from firstsignal.reading import assign, build_requests, mask, prepare, successes

GROUPS = pd.DataFrame(
    [{"make": "CHEVROLET", "model": "BOLT EV", "system": "electrical"}], index=[42]
)


def visible(n):
    return pd.DataFrame(
        {
            "group": 42,
            "odi": [str(i) for i in range(n)],
            "recent": [i % 2 == 0 for i in range(n)],
            "text": [f"My 2020 Chevy Bolt lost power {i}" for i in range(n)],
        }
    )


def test_mask_hides_the_vehicle_years_and_recalls():
    text = "2019 Chevrolet BOLT EV, chevy dealer cited recall 21V-650, VIN 1G1FY6S00L4100001"
    assert mask(text, "CHEVROLET", "BOLT EV") == (
        "[YEAR] [VEHICLE] [VEHICLE], [VEHICLE] dealer cited recall [RECALL], VIN [VIN]"
    )


def test_mask_catches_plurals_short_dates_and_links():
    text = "Our 20 SPRINTERS rolled on 1/5/22, see HTTPS://YOUTU.BE/abc. The sprint ended"
    assert mask(text, "FREIGHTLINER", "SPRINTER") == (
        "Our 20 [VEHICLE] rolled on [DATE], see [LINK] The sprint ended"
    )


def test_request_reveals_neither_vehicle_nor_which_complaints_are_recent():
    request = build_requests(prepare(visible(6), GROUPS), GROUPS)[0]
    sent = json.dumps(dict(request["params"]), default=str).lower()
    assert not any(word in sent for word in ("chevy", "bolt", "2020", "recent"))
    assert request["custom_id"] == "group-42" and sent.count("<complaint id") == 6


def test_large_groups_are_sampled_and_numbered_from_one():
    prepared = prepare(visible(500), GROUPS)
    assert prepared["id"].tolist() == list(range(1, 201)) and prepared["odi"].is_unique


def reading(ids, quote, quote_id=1):
    failure = {
        "name": "power loss",
        "part": "battery",
        "consequence": "loss of function",
        "complaint_ids": ids,
        "quote": quote,
        "quote_id": quote_id,
    }
    return {"failures": [failure, {**failure, "complaint_ids": [2, 3]}], "unclear_ids": []}


def test_bad_ids_and_invented_quotes_are_caught():
    prepared = prepare(visible(4), GROUPS)
    table, checks = assign(prepared, {42: {"reading": reading([1, 2, 99], "caught fire")}})
    assert table["failure"].tolist() == [0, 0, 1]
    assert checks == {"complaints": 4, "placed": 3, "quotes": 2, "exact quotes": 0}


def test_real_quotes_pass():
    prepared = prepare(visible(4), GROUPS)
    _, checks = assign(prepared, {42: {"reading": reading([1], "[VEHICLE]  lost power")}})
    assert checks["exact quotes"] == 2


def test_cut_off_and_invalid_answers_are_skipped():
    def item(group, stop="end_turn", text=None, kind="succeeded"):
        text = text or json.dumps(reading([1], "x"))
        usage = NS(input_tokens=1, output_tokens=1)
        blocks = [NS(type="thinking"), NS(type="text", text=text)]
        message = NS(stop_reason=stop, content=blocks, model="m", usage=usage)
        return NS(custom_id=f"group-{group}", result=NS(type=kind, message=message))

    items = [
        item(1),
        item(2, stop="max_tokens"),
        item(3, stop="refusal"),
        item(4, text="{"),
        item(5, kind="errored"),
    ]
    client = NS(messages=NS(batches=NS(results=lambda _id: items)))
    assert [row["group"] for row in successes(client, "batch")] == [1]
