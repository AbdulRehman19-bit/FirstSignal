import json
from types import SimpleNamespace as NS

import groq
import httpx
import pandas as pd
import pytest

from firstsignal.reading import (
    MODEL,
    assign,
    build_requests,
    load_readings,
    mask,
    prepare,
    read_all,
)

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
    requests = build_requests(prepare(visible(6), GROUPS), GROUPS)
    sent = json.dumps(requests[42]["messages"]).lower()
    assert not any(word in sent for word in ("chevy", "bolt", "2020", "recent"))
    assert list(requests) == [42] and sent.count("<complaint id") == 6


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


def fake_client(answers):
    """Stands in for Groq: each request's model name picks its answer."""

    def create(model, **_):
        answer = answers[model]
        if isinstance(answer, Exception):
            raise answer
        reason, text = answer
        choice = NS(finish_reason=reason, message=NS(content=text))
        return NS(choices=[choice], usage=NS(prompt_tokens=10, completion_tokens=5))

    return NS(chat=NS(completions=NS(create=create)))


def http_error(kind, status):
    response = httpx.Response(status, request=httpx.Request("POST", "https://example.test"))
    return kind("no", response=response, body=None)


def test_failed_answers_are_reported_not_dropped():
    client = fake_client(
        {
            "good": ("stop", json.dumps(reading([1], "x"))),
            "cut off": ("length", "{"),
            "wrong shape": ("stop", "{}"),
            "server error": http_error(groq.InternalServerError, 500),
        }
    )
    names = ["good", "cut off", "wrong shape", "server error"]
    rows = {r["group"]: r for r in read_all(client, {i: {"model": n} for i, n in enumerate(names)})}
    assert len(rows) == 4 and "error" not in rows[0]
    assert all("error" in rows[i] for i in (1, 2, 3))


@pytest.mark.parametrize(
    ("kind", "status"), [(groq.AuthenticationError, 401), (groq.APIStatusError, 413)]
)
def test_errors_that_retrying_cannot_fix_stop_the_run(kind, status):
    client = fake_client({"m": http_error(kind, status)})
    with pytest.raises(kind):
        list(read_all(client, {1: {"model": "m"}}))


def test_answers_from_another_model_are_ignored(tmp_path):
    path = tmp_path / "readings.jsonl"
    rows = [{"group": 1, "model": MODEL}, {"group": 2, "model": "other"}]
    path.write_text("\n".join(map(json.dumps, rows)))
    assert list(load_readings(path)) == [1]
