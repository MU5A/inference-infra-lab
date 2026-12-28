"""Day 9's analysis on synthetic data: every prediction can hold and can fail."""

from __future__ import annotations

import copy
import json

import pytest

from inferlab import constrain_study as study
from inferlab import extraction as ex

ESSAY = "The ticket is about a service."


def reply(style, constraint, number):
    facts = ex.task(number)[1]
    good = json.dumps(facts)
    if constraint == "schema":
        # without being asked, every other reply has the shape but a wrong number
        wrong = style == "unasked" and number % 2
        return json.dumps(facts | {"ticket": 1}) if wrong else good
    if style == "unasked":
        return ESSAY if constraint == "none" else json.dumps(ESSAY)
    return f"```json\n{good}\n```" if constraint == "none" else good


def validity_data(tasks=20):
    def cell(style, constraint):
        return {
            "replies": [
                {
                    "task": n,
                    "text": reply(style, constraint, n),
                    "tokens": 40,
                    "prompt_tokens": 90,
                    "finish_reason": "stop",
                }
                for n in range(tasks)
            ],
            "probe": {"drift": []},
        }

    cells = {f"{s} | {c}": cell(s, c) for s, c in study.CELLS}
    return {"rounds": [{"cells": copy.deepcopy(cells)} for _ in range(3)]}


MS = {
    study.FREE: 6.0,
    study.ANYTHING: 6.1,
    study.CAPITALS: 8.0,
    study.DICTATED: 10.0,
    study.RECORDS: 6.0,
    study.RECORDS_SCHEMA: 6.3,
}


def speed_data(ms=MS, wobble=(1.0, 1.01, 0.99)):
    def condition(name, factor):
        rows = [
            {
                "decode_tps": 1000 / (ms[name] * factor * f),
                "ttft_s": 0.1,
                "text_sha256": f"{study.BASE[name] if name == study.ANYTHING else name} {i}",
            }
            for i, f in enumerate((1.0, 1.02, 0.98))
        ]
        return {
            "requests": rows,
            "probe": {"drift": []},
            "neighbours": {"contended": False},
        }

    return {"rounds": [{"conditions": {n: condition(n, w) for n in study.SPEED}} for w in wobble]}


FORCED = {
    "speed": {
        n: {"forced": f, "tokens": 100}
        for n, f in zip(study.SPEED, (0, 0, 50, 80, 0, 10), strict=True)
    },
    "validity": {
        f"{s} | {c}": {"forced": 5, "tokens": 50, "replies_with_none": 15} for s, c in study.CELLS
    },
}


def fence_reply(number, generated, forced):
    good = json.dumps(ex.task(number)[1])
    text = f"```json\n{good}\n```" if generated else good
    return {"task": number, "text": good, "generated": text, "forced": forced, "tokens": 40}


FENCE = {
    "rounds": [
        {
            "response format": [fence_reply(n, True, 0) for n in range(20)],
            "bare grammar": [fence_reply(n, False, 1 + n % 2) for n in range(20)],
        }
    ]
    * 3
}
TOY = {
    "completion": {
        "seeds": 200,
        "vocabulary": 100,
        "complete": {"64": {"no mask": 0, "plain mask": 60, "budget-aware mask": 200}},
    },
    "work": {
        "tokens": 10,
        "distinct_states": 5,
        "steps_per_token": {"scan": 100.0, "trie": 80.0, "cached trie": 10.0},
        "lazy_steps_per_token": {"0.5": 51.0},
    },
    "distribution": study.toy_distribution(),
}


def outcomes(validity=None, speed=None, toy=TOY):
    a = study.analyze(validity or validity_data(), speed or speed_data(), FORCED, FENCE, toy)
    return {v["number"]: v["outcome"] for v in a["verdicts"]}


def test_all_twelve_predictions_can_hold():
    assert outcomes() == {str(n): "held" for n in range(1, 13)}


def test_the_figures_are_medians_over_processes():
    s = study.speed_figures(speed_data(), FORCED)
    assert s[study.FREE]["decode_tps"]["median"] == pytest.approx(1000 / 6)
    assert s[study.FREE]["ms_per_token"] == pytest.approx(6.0)
    assert s[study.DICTATED]["speed_against_base"] == pytest.approx(0.6)
    assert s[study.DICTATED]["added_ms_per_token"]["median"] == pytest.approx(4.0)
    assert s[study.DICTATED]["added_ms_per_forced_token"] == pytest.approx(5.0)
    assert s[study.ANYTHING]["added_ms_per_forced_token"] is None
    assert s[study.RECORDS_SCHEMA]["speed_against_base"] == pytest.approx(6 / 6.3)


def _text(data, cell, text, process=1, count=1):
    for r in data["rounds"][process]["cells"][cell]["replies"][:count]:
        r["text"] = text(r["task"]) if callable(text) else text
    return data


def _facts(number):
    return json.dumps(ex.task(number)[1])


@pytest.mark.parametrize(
    "number, cell, text, count",
    [
        ("1", "asked | none", _facts, 11),
        ("2", "asked | none", ESSAY, 5),
        ("3", "asked | schema", ESSAY, 1),
        ("3", "unasked | schema", "{}", 1),
        ("4", "unasked | any JSON", ESSAY, 2),
        ("4", "unasked | any JSON", _facts, 3),
        ("5", "unasked | none", "1", 1),
        ("6", "asked | schema", '{"ticket": 1}', 3),
        ("7", "unasked | schema", _facts, 18),
    ],
)
def test_one_process_past_the_limit_fails_a_validity_prediction(number, cell, text, count):
    assert outcomes(_text(validity_data(), cell, text, count=count))[number] == "failed"


@pytest.mark.parametrize(
    "number, name, ms",
    [
        ("8", study.ANYTHING, 6.4),
        ("9", study.DICTATED, 6.5),
        ("9", study.DICTATED, 15.0),
        ("10", study.RECORDS_SCHEMA, 6.8),
    ],
)
def test_a_speed_past_the_limit_fails_its_prediction(number, name, ms):
    assert outcomes(speed=speed_data(MS | {name: ms}))[number] == "failed"


def test_a_different_text_under_the_open_grammar_fails_prediction_8():
    data = speed_data()
    data["rounds"][2]["conditions"][study.ANYTHING]["requests"][0]["text_sha256"] = "other"
    assert outcomes(speed=data)["8"] == "failed"


def test_an_unsteady_or_drifted_figure_judges_nothing():
    seen = outcomes(speed=speed_data(wobble=(1.0, 1.4, 0.8)))
    assert [seen[n] for n in ("8", "9", "10")] == ["not judged"] * 3 and seen["11"] == "held"
    data = speed_data()
    data["rounds"][0]["conditions"][study.RECORDS]["probe"]["drift"] = ["slow"]
    seen = outcomes(speed=data)
    assert (seen["9"], seen["10"]) == ("held", "not judged")
    a = study.analyze(validity_data(), data, FORCED, FENCE, TOY)
    assert a["speed_steps_drifted"] == 1 and "(unstable)" in study.speed_table(a)


@pytest.mark.parametrize("field, value", [("plain mask", 100), ("budget-aware mask", 199)])
def test_the_toy_completion_prediction_can_fail(field, value):
    toy = copy.deepcopy(TOY)
    toy["completion"]["complete"]["64"][field] = value
    assert outcomes(toy=toy)["12"] == "failed"


def test_the_toy_work_prediction_can_fail():
    toy = copy.deepcopy(TOY)
    toy["work"]["steps_per_token"]["cached trie"] = 21.0
    assert outcomes(toy=toy)["11"] == "failed"


def test_a_reply_that_changes_between_processes_is_noticed():
    a = study.analyze(validity_data(), speed_data(), FORCED, FENCE, TOY)
    assert all(c["same_text_in_every_process"] for c in a["validity"].values())
    data = _text(validity_data(), "asked | none", ESSAY)
    a = study.analyze(data, speed_data(), FORCED, FENCE, TOY)
    assert not a["validity"]["asked | none"]["same_text_in_every_process"]
    assert "19 to 20" in study.validity_table(a)


def test_forced_tokens_are_those_that_were_not_the_first_choice():
    def entry(chosen, first):
        return {"id": chosen, "top_logprobs": [{"id": first}]}

    content = [entry(1, 1), entry(2, 9), entry(3, 3)]
    assert study.forced_tokens([{"choices": [{"logprobs": {"content": content}}]}]) == (1, 3)


def test_the_order_of_conditions_changes_and_loses_none():
    orders = [study.rotated(study.SPEED, r) for r in range(3)]
    assert len({o[0] for o in orders}) == 3
    assert all(sorted(o) == sorted(study.SPEED) for o in orders)


def test_the_requests_carry_the_right_constraint():
    assert study.validity_constraint("none") == study.speed_constraint(study.FREE) == {}
    asked = study.validity_constraint("schema")["response_format"]["json_schema"]["schema"]
    assert asked == ex.SCHEMA
    literal = study.speed_constraint(study.DICTATED)["grammar"]
    assert study.dictated_text() in literal and len(study.dictated_text()) == 3000


def test_the_toy_study_on_a_few_seeds():
    done = study.toy_completion(seeds=5)
    for budget, row in done["complete"].items():
        assert row["budget-aware mask"] == 5, budget
        assert row["no mask"] <= row["plain mask"] <= 5
    work = study.toy_work(seeds=2, budget=40)
    steps, lazy = work["steps_per_token"], work["lazy_steps_per_token"]
    assert steps["cached trie"] < steps["trie"] < steps["scan"]
    assert lazy["0.0"] > steps["scan"] > lazy["0.9"] >= lazy["0.99"]


def test_the_tables_render():
    a = study.analyze(validity_data(), speed_data(), FORCED, FENCE, TOY)
    text = study.render(a, TOY)
    assert "None" not in text and "none forced" in text
    assert text.count("| held |") == 12


def test_a_fence_that_was_generated_and_removed_is_counted():
    a = study.analyze(validity_data(), speed_data(), FORCED, FENCE, TOY)
    served, bare = a["fence"]["response format"][0], a["fence"]["bare grammar"][0]
    assert (served["generated_with_fence"], served["returned_with_fence"]) == (20, 0)
    assert (served["forced"], served["replies_with_none"], served["fits"]) == (0, 20, 20)
    assert (bare["generated_with_fence"], bare["forced"]) == (0, 30)
    assert (bare["replies_with_none"], bare["most_forced_in_a_reply"]) == (0, 2)


def test_right_answers_are_counted_by_fact():
    a = study.analyze(validity_data(), speed_data(), FORCED, FENCE, TOY)
    odd = a["by_fact"]["unasked | schema"]
    assert odd["right"] == {f: 10 if f == "ticket" else 20 for f in ex.FIELDS}
    resolved = sum(ex.task(n)[1]["resolved"] for n in range(20))
    assert a["reports_resolved"] == resolved
    said = {"true": resolved, "false": 20 - resolved, "neither": 0}
    assert odd["resolved_said"] == a["by_fact"]["asked | none"]["resolved_said"] == said
    assert a["by_fact"]["unasked | none"]["resolved_said"]["neither"] == 20


def test_the_bare_grammar_names_every_field_and_option_in_order():
    root = study.bare_grammar().splitlines()[0]
    places = [root.index(f'\\"{f}\\":') for f in ex.FIELDS]
    assert places == sorted(places)
    assert all(f'"\\"{v}\\""' in study.bare_grammar() for v in ex.SERVICES + ex.SEVERITIES)
