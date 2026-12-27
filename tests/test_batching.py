"""The simulator against cases worked out by hand. A step here costs 1 s, plus 0.1 s for each
sequence that gets a token, plus 0.01 s for each prompt token."""

from __future__ import annotations

import pytest

from inferlab.batching import Cost, Request, closed_loop, fit, mixed_trace, simulate
from inferlab.kvalloc import FirstFit, FixedSlots, Paged

COST = Cost(1.0, 0.1, 0.01)


def run(requests, memory=None, *, seats=4, **kw):
    return simulate(requests, memory or FixedSlots(4000, 1000), COST, max_sequences=seats, **kw)


def test_one_request_is_one_prompt_step_and_then_one_step_per_token():
    r = run([Request(5.0, 100, 4, 10)])
    assert r["ttft_s"]["median"] == pytest.approx(2.0)  # 1 + 100 * 0.01
    assert r["gap_s"]["min"] == pytest.approx(1.1) == r["gap_s"]["max"]
    assert r["makespan_s"] == pytest.approx(2.0 + 3 * 1.1)  # the wait before it arrived is free
    assert (r["steps"], r["output_tokens"], r["preemptions"]) == (4, 4, 0)
    assert r["live_share"] is None  # nobody ever queued


def test_a_continuous_batch_refills_a_seat_and_a_static_one_does_not():
    load = [Request(0, 100, 2, 9), Request(0, 100, 6, 9), Request(0, 100, 2, 9)]
    # continuous: prompts (3.0), one step of 2 (1.2), then the third prompt with one stream
    # (1 + .1 + 1 = 2.1), a step of 2 (1.2), and two steps of 1 (2.2)
    c = run(load, seats=2)
    assert c["makespan_s"] == pytest.approx(3.0 + 1.2 + 2.1 + 1.2 + 2 * 1.1)
    # static: prompts, then five steps of two rows although one is finished after the first,
    # then the third alone
    s = run(load, seats=2, static=True)
    assert s["makespan_s"] == pytest.approx(3.0 + 5 * 1.2 + 2.0 + 1.1)
    assert c["output_tokens"] == s["output_tokens"] == 10
    assert c["steps"] == 6 and s["steps"] == 8


def test_static_batching_does_not_wait_for_a_full_batch_but_late_requests_wait_for_it():
    s = run([Request(0, 100, 3, 9), Request(0.5, 100, 1, 9)], static=True)
    # the first ends at 2 + 2 * 1.1 = 4.2, and the second's prompt then takes 2
    assert s["ttft_s"]["max"] == pytest.approx(4.2 + 2.0 - 0.5)


def test_prompts_share_the_token_budget_after_the_running_sequences():
    r = run([Request(0, 100, 1, 9), Request(0, 100, 1, 9)], batch_tokens=150)
    # 100 + 50 prompt tokens (2.5 s), then the last 50 (1.5 s)
    assert (r["ttft_s"]["min"], r["ttft_s"]["max"]) == pytest.approx((2.5, 4.0))
    r = run([Request(0, 10, 9, 9), Request(1.05, 21, 1, 9)], batch_tokens=11)
    # one of the 11 goes to the stream, so 21 prompt tokens need steps of 10, 10 and 1
    assert r["ttft_s"]["max"] == pytest.approx(1.1 + 3 * 1.1 + 0.21 - 1.05)


def test_shares_are_taken_only_while_somebody_waits():
    r = run([Request(0, 100, 1, 9), Request(0, 300, 1, 9)], FixedSlots(1000, 1000), seats=4)
    assert r["queued_s"] == pytest.approx(2.0)  # the first request's only step
    assert r["live_share"] == pytest.approx(0.1)
    assert r["reserved_share"] == pytest.approx(1.0)
    assert r["mean_sequences"] == pytest.approx(1.0)


def test_the_newest_sequence_is_preempted_and_its_work_repeated():
    # Four blocks of 4. Each prompt takes one block and leaves two; each sequence needs a second
    # block for its first decode step and a third for cell 9, which only one of them can have.
    load = [Request(0, 4, 7, 8), Request(0, 4, 7, 8)]
    r = run(load, Paged(16, 4), seats=2)
    assert r["preemptions"] == 1
    assert r["reprocessed_tokens"] == 8  # its prompt and the four tokens it had been fed
    assert r["prompt_tokens_processed"] == 4 + 4 + 9  # the last produced token is processed too
    assert r["output_tokens"] == 14
    # 1.08 prompts, 4 steps of two, 2 of the first alone, then 9 cells again and one more token
    assert r["makespan_s"] == pytest.approx(1.08 + 4 * 1.2 + 2 * 1.1 + 1.09 + 1.1)
    assert r["gap_s"]["max"] == pytest.approx(2 * 1.1 + 1.09)


def test_a_newcomer_leaves_a_spare_block_for_each_running_sequence():
    load = [Request(0, 4, 3, 4), Request(0, 4, 1, 4)]
    r = run(load, Paged(8, 4), seats=2)  # two blocks: the second request must wait, not preempt
    assert r["preemptions"] == 0
    assert r["ttft_s"]["max"] == pytest.approx(1.04 + 2 * 1.1 + 1.04)


def test_a_request_that_does_not_fit_blocks_those_behind_it():
    load = [Request(0, 10, 5, 50), Request(0, 40, 1, 50), Request(0, 1, 1, 1)]
    r = run(load, FirstFit(100))
    assert r["ttft_s"]["min"] == pytest.approx(1.1)
    # the small one would have fitted from the start, and is served only with the second
    assert r["ttft_s"]["max"] == r["ttft_s"]["median"] == pytest.approx(1.1 + 4 * 1.1 + 1.41)


def test_a_closed_loop_client_sends_its_next_request_when_its_last_one_ends():
    load = closed_loop(2, 3, prompt=100, output=2)
    assert [r.after for r in load] == [None, None, 0, 1, 2, 3]
    r = run(load, seats=2)
    assert r["requests"] == 6 and r["ttft_s"]["max"] == pytest.approx(3.0)
    assert r["makespan_s"] == pytest.approx(3 * (3.0 + 1.2))


def test_the_fit_recovers_known_costs_and_refuses_nonsense():
    true = Cost(0.006, 0.0008, 0.0003)
    got = fit({n: 1 / true.step(n, 0) for n in (1, 2, 4)}, true.step(0, 285), 285)
    assert vars(got) == pytest.approx(vars(true))
    with pytest.raises(ValueError, match="not positive"):
        fit({1: 100, 2: 200}, 0.1, 285)  # more streams, faster steps
    with pytest.raises(ValueError, match="two levels"):
        fit({1: 100}, 0.1, 285)


def test_the_trace_is_seeded_bounded_and_near_its_means():
    a = mixed_trace(4000, 2.0, 1, prompt_mean=285, output_mean=128)
    assert a == mixed_trace(4000, 2.0, 1, prompt_mean=285, output_mean=128)
    assert a != mixed_trace(4000, 2.0, 2, prompt_mean=285, output_mean=128)
    assert all(16 <= r.prompt <= 512 and 1 <= r.output <= 512 == r.limit for r in a)
    assert a[-1].arrival == pytest.approx(2000, rel=0.1)
    # the caps pull both means a little under their targets
    assert 0.85 * 285 < sum(r.prompt for r in a) / 4000 < 285
    assert 0.9 * 128 < sum(r.output for r in a) / 4000 < 1.03 * 128
    waiting = mixed_trace(4000, None, 1, prompt_mean=285, output_mean=128)
    assert {r.arrival for r in waiting} == {0.0}
    assert [(r.prompt, r.output) for r in waiting] == [(r.prompt, r.output) for r in a]


@pytest.mark.parametrize(
    "request_, memory, kw",
    [
        (Request(0, 10, 5, 4), FixedSlots(100, 100), {}),  # longer than its own limit
        (Request(0, 0, 5, 5), FixedSlots(100, 100), {}),
        (Request(0, 50, 5, 51), FixedSlots(100, 100), {}),  # could outgrow its slot
        (Request(0, 10, 5, 5), Paged(100, 10), {"static": True}),
        (Request(0, 10, 5, 5), FixedSlots(100, 100), {"batch_tokens": 4}),
    ],
)
def test_what_cannot_be_simulated_is_refused(request_, memory, kw):
    with pytest.raises(ValueError):
        run([request_], memory, **kw)


def test_an_empty_engine_that_refuses_a_request_stops_the_run():
    class Refuses(FirstFit):
        def holes(self):
            return []

    with pytest.raises(RuntimeError, match="empty engine"):
        run([Request(0, 10, 5, 5)], Refuses(100))


def test_headroom_can_be_set_in_cells_and_zero_admits_at_once():
    load = [Request(0, 4, 3, 4), Request(0, 4, 1, 4)]
    # two blocks of 4: with no headroom the second prompt gets the last one straight away
    r = run(load, Paged(8, 4), seats=2, headroom=0)
    assert r["ttft_s"]["max"] == pytest.approx(1.08)
    # five cells for the one running sequence are two blocks, so it waits
    r = run(load, Paged(12, 4), seats=2, headroom=5)
    assert r["ttft_s"]["max"] > 2
    r = run(load, Paged(12, 4), seats=2, headroom=4)
    assert r["ttft_s"]["max"] == pytest.approx(1.08)
