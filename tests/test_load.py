"""The closed-loop load generator, checked against a fake server with known timing."""

from __future__ import annotations

import pytest

from inferlab import load, runner
from inferlab.client import StreamResult
from inferlab.fakeserver import Behavior, FakeServer


def reply(start_ms, first_ms, end_ms, tokens=4, error=None, finish="length", cached=0):
    ms = 1_000_000
    gap = (end_ms - first_ms) / (tokens - 1)
    return StreamResult(
        start_ns=start_ms * ms,
        end_ns=end_ms * ms,
        text_arrivals_ns=[] if error else [int((first_ms + i * gap) * ms) for i in range(tokens)],
        usage=None
        if error
        else {
            "completion_tokens": tokens,
            "prompt_tokens": 50,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
        finish_reason=finish,
        error=error,
    )


def test_prompts_differ_from_their_first_word_and_repeat_exactly():
    prompts = [load.prompt(n) for n in range(1000, 1200)]
    assert len({p.split()[0] for p in prompts}) == 200
    assert prompts[7] == load.prompt(1007)
    assert max(map(len, prompts)) - min(map(len, prompts)) < 60


def test_payload_is_greedy_and_carries_no_seed_because_mlx_will_not_batch_a_seeded_request():
    body = load.payload("m", 3, 9, {"cache_prompt": False})
    assert body["temperature"] == 0.0 and body["max_tokens"] == 9 and body["model"] == "m"
    assert body["cache_prompt"] is False and "seed" not in body
    assert body["messages"][0]["content"] == load.prompt(3)


def test_throughput_is_all_tokens_over_first_send_to_last_end():
    level = load.summarize_level([reply(0, 100, 400), reply(100, 300, 1000)], clients=2)
    assert level["wall_s"] == pytest.approx(1.0)
    assert level["output_tps"] == pytest.approx(8.0)
    assert level["ttft_s"]["min"] == pytest.approx(0.1)
    assert level["ttft_s"]["max"] == pytest.approx(0.2)
    assert level["stream_tps"]["max"] == pytest.approx(10.0)
    assert load.problems(level, 4) == []


def test_failed_requests_and_short_replies_are_problems():
    failed = load.summarize_level([reply(0, 1, 9), reply(0, 1, 9, error="http 500")], 2)
    assert failed["failed"] == 1 and failed["output_tokens"] == 4
    assert "1 of 2 requests failed" in load.problems(failed, 4)[0]
    short = load.summarize_level([reply(0, 1, 9), reply(0, 1, 9, tokens=3)], 2)
    assert load.problems(short, 4) == ["replies were not all 4 tokens: [3, 4]"]
    guessed = reply(0, 1, 9)
    guessed.usage = None
    assert "did not report" in load.problems(load.summarize_level([guessed], 1), 4)[0]


def test_reused_prompt_tokens_are_reported():
    level = load.summarize_level([reply(0, 1, 9, cached=3), reply(0, 1, 9)], 2)
    assert level["max_cached_tokens"] == 3


def test_clients_run_at_the_same_time_and_each_sends_its_requests_in_turn():
    with FakeServer(Behavior(first_delay_s=0.05, interval_s=0.01, n_tokens=6)) as server:
        pairs = [runner.http_sender(server.url) for _ in range(4)]
        work = [[load.payload("m", 10 * i + j, 6) for j in range(2)] for i in range(4)]
        level = load.run_level([s for s, _ in pairs], work)
        for _, client in pairs:
            client.close()
    assert level["requests"] == 8 and level["failed"] == 0
    # two requests in turn take at least 0.2 s; eight in turn would take at least 0.8 s
    assert 0.2 <= level["wall_s"] < 0.6


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_client_that_dies_is_an_error_and_not_a_smaller_result():
    def broken(_body):
        raise ValueError("boom")

    with pytest.raises(RuntimeError, match="died"):
        load.run_level([broken], [[{}]])


def test_run_level_needs_work_for_every_client():
    with pytest.raises(ValueError):
        load.run_level([], [])
    with pytest.raises(ValueError):
        load.run_level([lambda b: None], [[], []])
