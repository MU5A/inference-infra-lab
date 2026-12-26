"""Day 8's committed simulation must be what the code produces from Day 7's committed results, each
prediction's limit must be able to fail, and the figures the write-up quotes are pinned here."""

from __future__ import annotations

import copy
import json
import pathlib
import sys

import pytest

from inferlab import batching_study as study
from inferlab import serving as sv
from test_day6_results import same

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "days" / "08-continuous-batching" / "results"

pytestmark = pytest.mark.skipif(
    not (RESULTS / "simulation.json").exists(), reason="no Day 8 results committed"
)


@pytest.fixture(scope="module")
def data():
    return json.loads((RESULTS / "simulation.json").read_text())


@pytest.fixture(scope="module")
def inputs():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from day08_run import day7_inputs
    finally:
        sys.path.pop(0)
    return day7_inputs()


def test_the_first_seed_simulated_again_gives_the_committed_figures(data, inputs):
    again = json.loads(json.dumps(study.run(*inputs, seeds=(1,), rates=(2.0,))))
    assert same(again["cost"], data["cost"]) and same(again["replay"], data["replay"])
    for name in study.POLICIES:
        assert same(again["backlog"][name][0], data["backlog"][name][0])
        assert same(again["arrivals"][name]["2.0"][0], data["arrivals"][name]["2.0"][0])
    for b, runs in again["blocks"].items():
        assert same(runs[0], data["blocks"][b][0])
    for b, by in again["headroom"].items():
        for h, runs in by.items():
            assert same(runs[0], data["headroom"][b][h][0])


def test_the_verdicts_and_tables_are_what_the_simulation_gives(data):
    verdicts = json.loads((RESULTS / "verdicts.json").read_text())
    assert study.judge(data) == verdicts
    assert study.render(data, verdicts).strip() == (RESULTS / "tables.md").read_text().strip()


def test_every_run_served_every_token_of_the_same_five_traces(data):
    cells = [*data["backlog"].values(), *data["blocks"].values()]
    cells += [runs for by in data["arrivals"].values() for runs in by.values()]
    cells += [runs for by in data["headroom"].values() for runs in by.values()]
    assert len(cells) == 4 + 4 + 20 + 9
    for runs in cells:
        assert [r["seed"] for r in runs] == list(study.SEEDS)
        for r in runs:
            expected = data["traces"][str(r["seed"])]["output_mean"] * study.COUNT
            assert r["requests"] == study.COUNT and r["output_tokens"] == pytest.approx(expected)


def test_the_cost_line_is_never_used_beyond_the_streams_day_7_measured(data):
    assert data["settings"]["max_sequences"] == max(sv.CLIENTS)


def _outcome(data, number):
    return next(v["outcome"] for v in study.judge(data) if v["number"] == number)


def _scaled(data, path, key, factor):
    """A copy with one quantity of the first seed changed, so that one prediction must flip."""
    out = copy.deepcopy(data)
    row = out
    for step in path:
        row = row[step]
    row[key] *= factor
    return out


def test_the_pinned_outcome_of_each_prediction(data):
    outcomes = {v["number"]: v["outcome"] for v in study.judge(data)}
    failed = {"1", "6", "7", "8"}
    assert outcomes == {str(n): "failed" if str(n) in failed else "held" for n in range(1, 11)}


@pytest.mark.parametrize(
    "number, path, key, factor",
    [
        ("2", ("replay", 4, "ratio"), "ttft_s", 2.0),
        ("3", ("backlog", study.SLOTS, 0), "output_tps", 0.83),
        ("4", ("backlog", study.PAGED, 0), "output_tps", 0.92),
        ("5", ("backlog", study.SLOTS, 0), "live_share", 1.5),
        ("5", ("backlog", study.PAGED, 0), "live_share", 0.92),
        ("9", ("arrivals", study.STATIC, "2.0", 0, "ttft_s"), "p95", 0.3),
        ("10", ("backlog", study.STATIC, 0, "gap_s"), "p99", 2.3),
    ],
)
def test_one_seed_past_the_limit_is_enough_to_fail_a_prediction(data, number, path, key, factor):
    assert _outcome(data, number) == "held"
    assert _outcome(_scaled(data, path, key, factor), number) == "failed"


def test_the_failed_predictions_would_hold_if_every_seed_were_inside_the_limits(data):
    good = copy.deepcopy(data)
    for r in good["replay"]:
        r["ratio"]["output_tps"] = 1.149
    for i in range(len(study.SEEDS)):
        slots = good["backlog"][study.SLOTS][i]["output_tps"]
        good["backlog"][study.REGIONS][i]["output_tps"] = slots * 1.01
        good["blocks"]["1"][i]["output_tps"] = good["blocks"]["16"][i]["output_tps"] * 1.02
        paged = good["backlog"][study.PAGED][i]
        paged["reprocessed_tokens"] = 0.099 * paged["prompt_tokens_processed"]
    assert {_outcome(good, n) for n in ("1", "6", "7", "8")} == {"held"}
    good["backlog"][study.REGIONS][0]["no_hole_refusals"] = 0
    assert _outcome(good, "6") == "failed"
    good["blocks"]["256"][0]["output_tps"] = good["blocks"]["16"][0]["output_tps"] * 0.96
    assert _outcome(good, "7") == "failed"


def test_unsteady_day_7_figures_neither_calibrate_nor_judge(data, inputs):
    day7 = copy.deepcopy(inputs[0])
    day7["configs"][sv.L16]["stream_tps"]["4"]["stable"] = False
    with pytest.raises(ValueError, match="did not repeat"):
        study.calibrate(day7, inputs[1])
    shaky = copy.deepcopy(data)
    shaky["replay"][4]["stable"]["ttft_s"] = False
    with pytest.raises(ValueError, match="steady"):
        study.judge(shaky)


def test_the_figures_the_write_up_quotes(data):
    def seen(rows, read, digits=0):
        return study._range(rows, read, digits)

    b = data["backlog"]
    assert seen(b[study.STATIC], study._tps) == "193 (184 to 197)"
    assert seen(b[study.SLOTS], study._tps) == "345 (333 to 345)"
    assert seen(b[study.REGIONS], study._tps) == "344 (329 to 352)"
    assert seen(b[study.PAGED], study._tps) == "465 (450 to 477)"
    text = {v["number"]: v["checks"][0]["text"] for v in study.judge(data)}
    assert text["3"].startswith("continuous / static: 1.75 to 1.82 ")
    assert text["4"].startswith("paged / slots: 1.35 to 1.38 ")
    assert text["9"].startswith("static / continuous: 13.5 to 64.5 ")
    for by in zip(data["headroom"]["1"].values(), data["headroom"]["16"].values(), strict=True):
        one, sixteen = by
        medians = [study.over_seeds(runs, study._tps)["median"] for runs in by]
        assert medians[0] == pytest.approx(medians[1], rel=0.01)
        for a, b in zip(one, sixteen, strict=True):
            assert a["output_tps"] == pytest.approx(b["output_tps"], rel=0.023)
    held = [r for r in data["replay"] if (r["config"], r["clients"]) in study.HELD_OUT]
    ratios = [f"{r['ratio']['output_tps']:.2f}" for r in held]
    assert ratios == ["0.96", "1.13", "1.16", "0.92"]
