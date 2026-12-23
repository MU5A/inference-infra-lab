"""Day 7's committed results must be internally consistent, the analysis must be what the committed
inputs produce, and the figures the write-up quotes are pinned here."""

from __future__ import annotations

import json
import pathlib

import pytest

from inferlab import serving as sv
from inferlab import serving_report as report
from test_day6_results import same

ROOT = pathlib.Path(__file__).resolve().parents[1]
DAY = ROOT / "days" / "07-serving-engines"
RESULTS = DAY / "results"
DAY6 = ROOT / "days" / "06-prefill-decode" / "results" / "analysis.json"

pytestmark = pytest.mark.skipif(
    not (RESULTS / "serve.json").exists(), reason="no Day 7 results committed"
)


def load(path: pathlib.Path):
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def serve():
    return load(RESULTS / "serve.json")


@pytest.fixture(scope="module")
def analysis():
    return load(RESULTS / "analysis.json")


def test_the_committed_analysis_and_tables_are_what_the_committed_inputs_produce(serve, analysis):
    recomputed = report.analyze(serve, load(RESULTS / "client.json"), load(DAY6))
    assert same(json.loads(json.dumps(recomputed)), analysis)
    assert report.render(analysis).strip() == (RESULTS / "tables.md").read_text().strip()


def test_every_configuration_ran_three_processes_with_the_slots_it_was_meant_to_have(serve):
    assert set(serve["configs"]) == set(sv.CONFIGS)
    for name, config in serve["configs"].items():
        expected = {"ollama": config["slots"] or 1, "mlx": None}.get(
            config["engine"], config["slots"]
        )
        assert [r["round"] for r in config["runs"]] == [0, 1, 2], name
        assert {r["slots_reported"] for r in config["runs"]} == {expected}, name


def test_every_reply_was_full_length_and_none_failed(serve):
    for config in serve["configs"].values():
        for run in config["runs"]:
            for n in sv.CLIENTS:
                level = run["levels"][str(n)]
                assert level["requests"] == n * sv.requests_per_client(n)
                assert level["failed"] == 0 and level["tokens_per_reply"] == [sv.MAX_TOKENS]
                assert level["max_cached_tokens"] <= (27 if config["engine"] == "mlx" else 0)


def test_the_documentation_study_is_complete_and_matches_its_table():
    study = load(DAY / "engines.json")
    assert report.check_facts(study) == []
    assert report.study_table(study).strip() == (RESULTS / "engines_table.md").read_text().strip()


def test_the_pinned_outcome_of_each_prediction(analysis):
    outcomes = {v["number"]: v["outcome"] for v in analysis["verdicts"]}
    shaky = dict.fromkeys(("1", "2", "4", "6", "8", "9"), "not judged")
    assert outcomes == shaky | {"3": "held", "5": "held", "7": "failed", "10": "held"}


def test_the_figures_the_write_up_quotes_are_steady_and_unchanged(analysis):
    quoted = {
        (sv.L1, "output_tps", 16): "140",
        (sv.L1, "ttft_s", 16): "13571",
        (sv.L16, "output_tps", 1): "137",
        (sv.L16, "output_tps", 16): "588",
        (sv.L16, "ttft_s", 1): "96",
        (sv.L16, "ttft_s", 16): "791",
        (sv.LO, "output_tps", 1): "140",
        (sv.LO, "output_tps", 8): "509",
        (sv.LO, "output_tps", 16): "600",
        (sv.OD, "output_tps", 16): "124",
        (sv.OD, "ttft_s", 16): "15349",
        (sv.O16, "output_tps", 16): "349",
        (sv.O16, "ttft_s", 16): "1313",
        (sv.MX, "output_tps", 1): "152",
        (sv.MX, "output_tps", 8): "421",
        (sv.MX, "output_tps", 16): "523",
    }
    for (name, metric, n), text in quoted.items():
        stats = analysis["configs"][name][metric][str(n)]
        scale = 1000 if metric == "ttft_s" else 1
        assert stats["stable"], (name, metric, n)
        assert f"{stats['median'] * scale:.0f}" == text, (name, metric, n)
    assert analysis["throughput_figures_stable"] == 20
    assert (analysis["levels"], analysis["levels_drifted"]) == (105, 20)
    steady = [w["ratio"] for w in analysis["wave"] if w["stable"]]
    assert len(steady) == 5 and f"{min(steady):.2f} {max(steady):.2f}" == "0.79 0.96"
