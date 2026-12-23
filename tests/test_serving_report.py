"""Day 7's report on synthetic data."""

from __future__ import annotations

import pytest

from inferlab import serving as sv
from inferlab import serving_report as report

DAY6 = {
    "models": {
        report.DAY6_MODEL: {"rates": {"tg@0": {"median": 100.0}, "pp@0": {"median": 1000.0}}}
    }
}
CLIENT = {"wall_over_ideal": [1.01, 1.02, 1.01]}


def level(clients, tps):
    return {
        "clients": clients,
        "requests": 8,
        "failed": 0,
        "output_tps": tps,
        "ttft_s": {"median": 0.1 * clients},
        "stream_tps": {"median": 200.0 / clients},
        "prompt_tokens": {"median": 100.0},
        "probe": {"after_tps": 160.0, "drift": []},
        "neighbours": {"contended": False},
    }


def serve_data(scale=(1.0, 1.01, 0.99)):
    return {
        "max_tokens": 50,
        "configs": {
            name: {
                "runs": [
                    {
                        "slots_reported": None,
                        "levels": {str(n): level(n, 80.0 * n * s) for n in sv.CLIENTS},
                    }
                    for s in scale
                ]
            }
            for name in sv.CONFIGS
        },
    }


def test_figures_are_medians_over_processes_and_speedup_is_against_one_client():
    a = report.analyze(serve_data(), CLIENT, DAY6)
    c = a["configs"][sv.L16]
    assert c["output_tps"]["4"]["median"] == pytest.approx(320.0)
    assert c["output_tps"]["4"]["runs"] == 3
    assert c["speedup"]["16"] == pytest.approx(16.0)
    assert c["ttft_s"]["2"]["median"] == pytest.approx(0.2)
    assert c["stream_tps"]["2"]["median"] == pytest.approx(100.0)
    assert a["requests"] == 8 * 5 * 3 * len(sv.CONFIGS) and a["failed"] == 0


def test_the_wave_rows_use_day_sixs_rates_and_the_measured_prompt_length():
    a = report.analyze(serve_data(), CLIENT, DAY6)
    row = next(w for w in a["wave"] if w["config"] == sv.L4 and w["clients"] == 4)
    assert row["modelled"] == pytest.approx(200 / 1.05)
    assert row["ratio"] == pytest.approx(320.0 / (200 / 1.05))


def test_an_unstable_figure_is_marked_in_the_tables_and_a_steady_one_is_not():
    steady = report.render(report.analyze(serve_data(), CLIENT, DAY6))
    shaky = report.render(report.analyze(serve_data((1.0, 1.6, 0.5)), CLIENT, DAY6))
    assert "(unstable)" not in steady and "| 80 (unstable) |" in shaky
    assert "not judged" in shaky and "not judged" not in steady


def test_the_tables_show_milliseconds_ranges_and_the_speedup():
    text = report.render(report.analyze(serve_data(), CLIENT, DAY6))
    assert f"| {sv.L1} | 100 | 200 | 400 | 800 | 1600 |" in text
    assert "79 to 81" in text and "| 16.00x |" in text


def test_a_level_that_ended_slow_makes_its_figure_unstable_even_if_the_runs_agree():
    data = serve_data()
    data["configs"][sv.MX]["runs"][1]["levels"]["16"]["probe"] = {"after_tps": 90, "drift": ["x"]}
    a = report.analyze(data, CLIENT, DAY6)
    assert not a["configs"][sv.MX]["output_tps"]["16"]["stable"]
    assert a["configs"][sv.MX]["output_tps"]["8"]["stable"]
    assert a["levels_drifted"] == 1 and a["levels"] == 105 and a["probe_after_tps_min"] == 90


def test_a_ratio_built_on_an_unstable_figure_is_marked():
    data = serve_data()
    for run, tps in zip(data["configs"][sv.L4]["runs"], (40.0, 80.0, 160.0), strict=True):
        run["levels"]["1"]["output_tps"] = tps
    a = report.analyze(data, CLIENT, DAY6)
    text = report.render(a)
    assert text.count("16.00x (unstable)") == 1
    assert [w["stable"] for w in a["wave"]].count(False) == 1
    assert "0.96 (unstable) |" in report.wave_table(a)
    assert a["throughput_figures_stable"] == 34


def study(fact):
    return {"engines": ["A"], "topics": ["T"], "facts": {"T": {"A": fact}}}


def test_a_documentation_fact_needs_a_source_or_an_explicit_not_found():
    assert report.check_facts(study({"text": "Yes", "url": "https://x.test/"})) == []
    assert report.check_facts(study({"text": "Not found on the pages", "url": None})) == []
    assert report.check_facts(study({"text": "Yes", "url": None})) == ["T, A: no source"]
    assert report.check_facts(study({"text": "", "url": "https://x.test/"})) == ["T, A: no entry"]
    assert report.check_facts({"engines": ["A"], "topics": ["T"], "facts": {}}) == [
        "T, A: no entry"
    ]


def test_the_study_table_links_each_source():
    table = report.study_table(study({"text": "Yes", "url": "https://x.test/"}))
    assert "| T | Yes ([source](https://x.test/)) |" in table
