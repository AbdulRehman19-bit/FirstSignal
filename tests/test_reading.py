import json
from types import SimpleNamespace as NS

import httpx2
import pandas as pd
import pytest
from google.genai import errors, types

from firstsignal import cli
from firstsignal.reading import (
    MODEL,
    PROMPT,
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
    sent = (requests[42]["contents"] + str(requests[42]["config"])).lower()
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
    return {"failures": [failure, {**failure, "complaint_ids": [2, 3]}], "unclear_ids": [3, 4]}


def test_bad_ids_and_invented_quotes_are_caught():
    prepared = prepare(visible(4), GROUPS)
    table, checks = assign(prepared, {42: {"reading": reading([1, 2, 99], "caught fire")}})
    assert table["failure"].tolist() == [0, 0, 1]
    assert checks == {
        "complaints": 4,
        "placed": 3,
        "unclear": 1,
        "quotes": 2,
        "exact quotes": 0,
    }


def test_real_quotes_pass():
    prepared = prepare(visible(4), GROUPS)
    _, checks = assign(prepared, {42: {"reading": reading([1], "[VEHICLE]  lost power")}})
    assert checks["exact quotes"] == 2


def fake_client(answers):
    """Stands in for Gemini: each request's model name picks its answer."""

    def generate_content(model, **_):
        answer = answers[model]
        if isinstance(answer, Exception):
            raise answer
        reason, text = answer
        usage = NS(prompt_token_count=10, candidates_token_count=5, thoughts_token_count=None)
        return NS(candidates=[NS(finish_reason=reason)], text=text, usage_metadata=usage)

    return NS(models=NS(generate_content=generate_content))


def client_error(code, quota=""):
    return errors.ClientError(code, {"error": {"message": "no", "status": "X", "quota": quota}})


STOP, CUT = types.FinishReason.STOP, types.FinishReason.MAX_TOKENS


def test_failed_answers_are_reported_not_dropped():
    answers = [
        (STOP, json.dumps(reading([1], "x"))),
        (CUT, "{"),
        (STOP, "{}"),
        (STOP, None),
        client_error(429, "RequestsPerMinute"),
        errors.ServerError(503, {"error": {"message": "busy", "status": "UNAVAILABLE"}}),
        httpx2.RemoteProtocolError("Server disconnected without sending a response."),
        httpx2.ReadTimeout("too slow"),
    ]
    client = fake_client(dict(enumerate(answers)))
    requests = {i: {"model": i} for i in range(len(answers))}
    rows = {row["group"]: row for row in read_all(client, requests, seconds_between=0)}
    assert rows[0]["output_tokens"] == 5 and "error" not in rows[0]
    assert len(rows) == 8 and all("error" in rows[i] for i in range(1, 8))


@pytest.mark.parametrize("error", [client_error(400), client_error(429, "RequestsPerDay")])
def test_errors_that_hit_every_request_stop_the_run(error):
    client = fake_client({"m": error})
    with pytest.raises(errors.ClientError):
        list(read_all(client, {1: {"model": "m"}}, seconds_between=0))


def test_answers_from_another_model_or_prompt_are_ignored(tmp_path):
    path = tmp_path / "readings.jsonl"
    rows = [
        {"group": 1, "model": MODEL, "prompt": PROMPT},
        {"group": 2, "model": "other", "prompt": PROMPT},
        {"group": 3, "model": MODEL, "prompt": "older"},
        {"group": 4, "model": MODEL},
    ]
    path.write_text("\n".join(map(json.dumps, rows)))
    assert list(load_readings(path)) == [1]


def test_failure_reasons_are_shown_even_when_the_daily_limit_stops_the_run(
    monkeypatch, tmp_path, capsys
):
    def rows(_client, _requests):
        yield {"group": 1, "error": "503 UNAVAILABLE"}
        yield {"group": 2, "reading": {}}
        details = {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED", "id": "PerDay"}}
        raise errors.ClientError(429, details)

    monkeypatch.setattr(cli, "connect", lambda: None)
    monkeypatch.setattr(cli.reading, "read_all", rows)
    path = tmp_path / "answers.jsonl"
    with pytest.raises(SystemExit, match="free limit is used up"):
        cli.send({1: {}, 2: {}, 3: {}}, path)
    assert "1 failed: 503 UNAVAILABLE" in capsys.readouterr().out
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1
