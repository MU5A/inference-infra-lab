"""Day 9's committed results must be consistent, the analysis must be what they produce, and the
figures the write-up quotes are pinned here."""

from __future__ import annotations

import json
import pathlib

import pytest

from inferlab import constrain_study as study
from inferlab import extraction as ex
from test_day6_results import same

RESULTS = (
    pathlib.Path(__file__).resolve().parents[1] / "days" / "09-constrained-decoding" / "results"
)

pytestmark = pytest.mark.skipif(
    not (RESULTS / "analysis.json").exists(), reason="no Day 9 results committed"
)


@pytest.fixture(scope="module")
def data():
    names = ("validity", "speed", "forced", "fence", "toy", "analysis")
    return {n: json.loads((RESULTS / f"{n}.json").read_text()) for n in names}


def test_the_committed_analysis_and_tables_are_what_the_committed_inputs_produce(data):
    inputs = [data[n] for n in ("validity", "speed", "forced", "fence", "toy")]
    assert same(json.loads(json.dumps(study.analyze(*inputs))), data["analysis"])
    rendered = study.render(data["analysis"], data["toy"])
    assert rendered.strip() == (RESULTS / "tables.md").read_text().strip()


def test_the_toy_study_gives_the_committed_figures_again(data):
    toy = data["toy"]
    assert same(json.loads(json.dumps(study.toy_work())), toy["work"])
    assert same(study.toy_distribution(), toy["distribution"])
    again = study.toy_completion(budgets=[64])["complete"]
    assert again["64"] == toy["completion"]["complete"]["64"]


def test_every_condition_ran_in_three_processes_on_the_same_prompts(data):
    tasks = list(range(100, 100 + study.TASKS))
    sizes = {style: set() for style in ex.STYLES}
    assert len(data["validity"]["rounds"]) == len(data["speed"]["rounds"]) == study.ROUNDS
    for r in data["validity"]["rounds"]:
        assert len(r["cells"]) == len(study.CELLS)
        for name, cell in r["cells"].items():
            assert [x["task"] for x in cell["replies"]] == tasks
            sizes[name.split(" | ")[0]].add(tuple(x["prompt_tokens"] for x in cell["replies"]))
    assert all(len(s) == 1 for s in sizes.values())  # no constraint changed a prompt
    for r in data["speed"]["rounds"]:
        assert set(r["conditions"]) == set(study.SPEED)
        for c in r["conditions"].values():
            assert [x["tokens"] for x in c["requests"]] == [256] * study.SPEED_REQUESTS
    for r in data["fence"]["rounds"]:
        assert all([x["task"] for x in r[name]] == tasks for name in study.FENCE)


def test_every_speed_figure_is_steady_and_all_predictions_held(data):
    a = data["analysis"]
    assert all(s["decode_tps"]["stable"] and s["ttft_s"]["stable"] for s in a["speed"].values())
    assert (a["speed_steps"], a["speed_steps_drifted"], a["speed_steps_contended"]) == (18, 0, 0)
    assert a["validity_steps_drifted"] == 6
    assert all(c["same_text_in_every_process"] for c in a["validity"].values())
    assert {v["outcome"] for v in a["verdicts"]} == {"held"} and len(a["verdicts"]) == 12


def test_the_two_clocks_agree_as_the_write_up_says(data):
    worst = max(
        abs(r["decode_tps"] / r["client_tps"] - 1)
        for d in data["speed"]["rounds"]
        for c in d["conditions"].values()
        for r in c["requests"]
    )
    assert f"{100 * worst:.1f}" == "1.2"
