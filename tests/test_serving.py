"""Day 7's wave model, run orders and prediction checks."""

from __future__ import annotations

import pytest

from inferlab import serving as sv


def fig(value, stable=True):
    return {"median": value, "stable": stable}


def good_figures():
    f = {}
    for config, clients, metric in {k for keys in sv.NEEDS.values() for k in keys}:
        f[(config, clients, metric)] = fig(100.0)
    f[(sv.L1, 1, "ttft_s")], f[(sv.L1, 16, "ttft_s")] = fig(0.1), fig(9.0)
    f[(sv.L16, 16, "output_tps")] = fig(400.0)
    f[(sv.L16, 16, "stream_tps")] = fig(50.0)
    f[(sv.MX, 1, "output_tps")] = fig(150.0)
    f[(sv.MX, 16, "output_tps")] = fig(600.0)
    model = {(c, n): f[(c, n, m)]["median"] for c, n, m in sv.NEEDS["4"]}
    return f, model


def outcomes(f, model):
    return {v["number"]: v["outcome"] for v in sv.judge(f, model)}


def test_the_wave_model_matches_hand_arithmetic():
    # one client: 100 prompt tokens at 1000/s = 0.1 s, 50 tokens at 100/s = 0.5 s
    assert sv.wave_throughput(1, 100, 50, 100, 1000) == pytest.approx(50 / 0.6)
    # four clients: 0.4 s of prompts, 50 steps of 10 + 3 ms = 0.65 s
    assert sv.wave_throughput(4, 100, 50, 100, 1000) == pytest.approx(200 / 1.05)


@pytest.mark.parametrize("bad", [(0, 1, 1, 1, 1), (1, 0, 1, 1, 1), (1, 1, 1, 0, 1)])
def test_the_wave_model_refuses_nonsense(bad):
    with pytest.raises(ValueError):
        sv.wave_throughput(*bad)


def test_every_round_covers_every_level_and_configuration_in_a_different_order():
    levels = [sv.level_order(r) for r in range(3)]
    configs = [sv.config_order(r) for r in range(3)]
    assert all(sorted(order) == list(sv.CLIENTS) for order in levels)
    assert all(sorted(order) == sorted(sv.CONFIGS) for order in configs)
    assert len({tuple(o) for o in levels}) == 3 and len({o[0] for o in configs}) == 3


def test_every_level_has_at_least_eight_requests():
    assert [sv.requests_per_client(n) * n for n in sv.CLIENTS] == [8, 8, 12, 24, 48]


def test_a_figure_needs_three_runs_that_agree():
    assert sv.across_runs([100, 101, 102])["stable"]
    assert not sv.across_runs([100, 101])["stable"]
    assert not sv.across_runs([100, 150, 200])["stable"]
    assert sv.across_runs([1, 5, 3])["median"] == 3


def test_the_good_case_holds_everywhere():
    assert set(outcomes(*good_figures()).values()) == {"held"}


@pytest.mark.parametrize(
    ("number", "key", "value"),
    [
        ("1", (sv.L1, 16, "output_tps"), 111.0),
        ("2", (sv.L1, 16, "ttft_s"), 4.9),
        ("3", (sv.L16, 16, "output_tps"), 299.0),
        ("4", (sv.L4, 2, "output_tps"), 131.0),
        ("5", (sv.L16, 16, "stream_tps"), 71.0),
        ("5", (sv.L16, 16, "stream_tps"), 29.0),
        ("6", (sv.L16, 1, "output_tps"), 89.0),
        ("7", (sv.O16, 16, "output_tps"), 79.0),
        ("8", (sv.OD, 16, "output_tps"), 131.0),
        ("9", (sv.MX, 1, "output_tps"), 99.0),
        ("10", (sv.MX, 16, "output_tps"), 449.0),
    ],
)
def test_each_prediction_can_fail_just_past_its_limit(number, key, value):
    f, model = good_figures()
    f[key] = fig(value)
    assert outcomes(f, model)[number] == "failed"


def test_an_unstable_figure_judges_nothing():
    f, model = good_figures()
    f[(sv.MX, 16, "output_tps")] = fig(600.0, stable=False)
    verdict = sv.judge(f, model)[-1]
    assert verdict["outcome"] == "not judged"
    assert "MLX server, 16 clients, output_tps did not repeat" in verdict["failures"][0]


def test_the_wave_prediction_covers_only_levels_with_a_slot_for_every_client():
    assert [(c, n) for c, n, _ in sv.NEEDS["4"]] == [
        (sv.L4, 1), (sv.L4, 2), (sv.L4, 4),
        (sv.L16, 1), (sv.L16, 2), (sv.L16, 4), (sv.L16, 8), (sv.L16, 16),
    ]  # fmt: skip
