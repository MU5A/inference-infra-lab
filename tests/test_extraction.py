"""The synthetic extraction tasks and the judging of replies, on replies written by hand."""

from __future__ import annotations

import json

import pytest

from inferlab import extraction as ex

FACTS = {
    "ticket": 4821,
    "service": "billing",
    "severity": "high",
    "minutes_down": 47,
    "resolved": True,
}


def test_a_task_is_the_same_every_time_and_states_all_its_facts():
    for number in range(100, 160):
        text, facts = ex.task(number)
        assert (text, facts) == ex.task(number)
        assert ex.fits(facts)
        assert f"Ticket {facts['ticket']} concerns the {facts['service']} service." in text
        assert f"severity as {facts['severity']}." in text
        assert f"for {facts['minutes_down']} minutes." in text
        assert ("has been fixed" in text) == facts["resolved"]
        assert ("still open" in text) != facts["resolved"]
    assert len({ex.task(n)[0] for n in range(100, 160)}) == 60


def test_only_one_way_of_asking_mentions_json():
    assert "JSON" in ex.prompt(1, "asked") and "json" not in ex.prompt(1, "unasked").lower()
    assert ex.task(1)[0] in ex.prompt(1, "asked") and ex.task(1)[0] in ex.prompt(1, "unasked")


def test_a_right_reply_is_right_and_a_fence_is_noticed():
    plain = json.dumps(FACTS)
    everything = {
        "parses": True,
        "fits": True,
        "parses_unfenced": True,
        "fits_unfenced": True,
        "fields": dict.fromkeys(ex.FIELDS, True),
        "right_fields": 5,
        "correct": True,
    }
    assert ex.judge(plain, FACTS) == everything
    fenced = ex.judge(f"Here it is:\n```json\n{plain}\n```\nDone.", FACTS)
    assert fenced == everything | {"parses": False, "fits": False}
    assert ex.unfence("```\n1\n```") == "1\n" and ex.unfence("no fence") == "no fence"


@pytest.mark.parametrize(
    "change, fits, right",
    [
        ({"ticket": 1}, True, 4),
        ({"ticket": "4821"}, False, 4),
        ({"minutes_down": 47.0}, False, 4),
        ({"minutes_down": True}, False, 4),
        ({"service": "Billing"}, False, 4),
        ({"severity": "urgent"}, False, 4),
        ({"resolved": 1}, False, 4),
        ({"extra": 1}, False, 5),
    ],
)
def test_a_wrong_value_and_a_wrong_shape_are_told_apart(change, fits, right):
    verdict = ex.judge(json.dumps(FACTS | change), FACTS)
    assert verdict["parses"]
    assert (verdict["fits"], verdict["fits_unfenced"]) == (fits, fits)
    assert verdict["right_fields"] == right == sum(verdict["fields"].values())
    assert not verdict["correct"]


def test_a_missing_key_and_a_reply_that_is_not_an_object():
    short = {k: v for k, v in FACTS.items() if k != "resolved"}
    assert not ex.judge(json.dumps(short), FACTS)["fits"]
    for text in ('"a string"', "[]", "7", "null"):
        verdict = ex.judge(text, FACTS)
        assert verdict["parses"] and not verdict["fits"] and verdict["right_fields"] == 0


@pytest.mark.parametrize("text", ["", "{", '{"a": NaN}', "Ticket 4821", "{'a': 1}"])
def test_what_is_not_json_does_not_parse(text):
    assert not ex.judge(text, FACTS)["parses"]


def test_what_a_reply_states_for_a_field():
    assert ex.stated('```json\n{"resolved": false}\n```', "resolved") is False
    assert ex.stated("[1]", "resolved") is None and ex.stated("{}", "resolved") is None
