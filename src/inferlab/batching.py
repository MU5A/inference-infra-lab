"""Day 8 (label S): a simulator of request batching, one engine step at a time.

In each step every running sequence gets one token, and waiting prompts are processed with what is
left of a budget of `batch_tokens`. That is the order the llama.cpp server at commit cbb1c1c uses
(tools/server/server-context.cpp: sampled tokens first, then prompts up to n_batch, 2,048 by
default). A step with s sequences and P prompt tokens takes

    base + per_sequence * s + per_prompt_token * P

`fit` sets the three constants from Day 7. Nothing here runs a model.

Continuous batching admits a waiting request whenever there is a seat and memory. Static batching
admits only into an empty engine and keeps every seat of the batch until its longest reply is done;
the finished rows still cost a sequence each, as padding does. Requests are admitted in order of
arrival, and one that does not fit blocks those behind it.

When a paged sequence cannot grow, the most recently admitted one is preempted: its memory is
freed, it goes back to the head of the queue, and its prompt and the tokens it had produced are
processed again later.
"""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from .stats import percentile, summarize

BATCH_TOKENS = 2048


@dataclass(frozen=True)
class Cost:
    base: float
    per_sequence: float
    per_prompt_token: float

    def step(self, sequences: int, prompt_tokens: int) -> float:
        return self.base + self.per_sequence * sequences + self.per_prompt_token * prompt_tokens


def fit(stream_tps: Mapping[int, float], ttft_s: float, prompt_tokens: float) -> Cost:
    """Least squares of the step time (1 / a stream's decode rate) against the number of streams,
    then the prompt cost that makes one lone request's first token arrive after `ttft_s`."""
    if len(stream_tps) < 2:
        raise ValueError("a line needs at least two levels")
    xs = list(stream_tps)
    ys = [1 / stream_tps[x] for x in xs]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum(
        (x - mx) ** 2 for x in xs
    )
    base = my - slope * mx
    cost = Cost(base, slope, (ttft_s - base) / prompt_tokens)
    if min(cost.base, cost.per_sequence, cost.per_prompt_token) <= 0:
        raise ValueError(f"the fit gave a cost that is not positive: {cost}")
    return cost


@dataclass(frozen=True)
class Request:
    arrival: float
    prompt: int
    output: int
    limit: int  # the most output tokens the client allows, which is all the engine knows
    after: int | None = None  # sent when that request ends, whatever `arrival` says


@dataclass(eq=False)  # two sequences are never the same one, whatever their fields say
class _Sequence:
    number: int
    request: Request
    arrival: float
    target: int = 0  # cells the current prefill has to fill
    filled: int = 0
    produced: int = 0
    done: bool = False
    times: list[float] = field(default_factory=list)

    @property
    def decoding(self) -> bool:
        return self.filled >= self.target


def simulate(
    requests: Sequence[Request],
    memory,
    cost: Cost,
    *,
    max_sequences: int,
    static: bool = False,
    batch_tokens: int = BATCH_TOKENS,
    headroom: int | None = None,
) -> dict:
    """A request is admitted to paged memory only if that leaves free room for the running
    sequences: one block each, or `headroom` cells each if given."""
    if static and memory.grows:
        raise ValueError("static batching here needs memory that is reserved in full")
    if max_sequences < 1 or batch_tokens <= max_sequences:
        raise ValueError("the token budget must exceed the number of sequences")
    for r in requests:
        if min(r.prompt, r.output) < 1 or r.output > r.limit:
            raise ValueError(f"not a valid request: {r}")
        if not memory.fits_alone(r.prompt + r.limit):
            raise ValueError(f"this request can never fit: {r}")

    sequences = [_Sequence(i, r, r.arrival) for i, r in enumerate(requests)]
    followers: dict[int, list[_Sequence]] = {}
    for s in sequences:
        if s.request.after is not None:
            followers.setdefault(s.request.after, []).append(s)
    future = deque(
        sorted((s for s in sequences if s.request.after is None), key=lambda s: s.arrival)
    )
    queue: deque[_Sequence] = deque()
    seats: list[_Sequence] = []  # in order of admission
    now = 0.0
    steps = preemptions = reprocessed = prompt_work = 0
    # time-weighted sums, taken only while somebody waits, so that draining does not count
    waited = live_time = reserved_time = seat_time = 0.0

    def finish(s: _Sequence) -> None:
        s.done = True
        if not static:
            seats.remove(s)
            memory.free(s.number)
        for f in followers.get(s.number, []):
            f.arrival = now
            queue.append(f)

    while future or queue or seats:
        if not queue and not seats:
            now = max(now, future[0].arrival)
        while future and future[0].arrival <= now:
            queue.append(future.popleft())

        if static and seats and all(s.done for s in seats):
            for s in seats:
                memory.free(s.number)
            seats.clear()
        if not (static and seats):
            while queue and len(seats) < max_sequences:
                s = queue[0]
                need = s.request.prompt + s.produced
                limit = s.request.prompt + s.request.limit
                spare = len(seats)
                if memory.grows and headroom is not None:
                    spare = memory.needed(spare * headroom)
                if not memory.admit(s.number, need, limit, spare=spare):
                    break
                queue.popleft()
                s.target, s.filled = need, 0
                seats.append(s)
        if not seats:
            if queue:  # nothing will ever free more room, so waiting would never end
                raise RuntimeError("an empty engine refused a request that fits alone")
            continue

        # every decoding sequence needs a cell for the token it is about to be fed
        for s in list(seats):
            if s.done or not s.decoding:
                continue
            while s in seats and not memory.grow(s.number, s.filled + 1):
                victim = seats.pop()
                memory.free(victim.number)
                reprocessed += victim.filled
                preemptions += 1
                victim.target = victim.filled = 0
                queue.appendleft(victim)

        decoding = [s for s in seats if s.decoding and not s.done]
        rows = len(decoding) + sum(s.done for s in seats)
        budget = batch_tokens - rows
        prefilled = 0
        ending: list[_Sequence] = []
        for s in seats:
            if s.decoding or budget == 0:
                continue
            chunk = min(budget, s.target - s.filled)
            s.filled += chunk
            budget -= chunk
            prefilled += chunk
            if s.decoding:
                ending.append(s)
        for s in decoding:
            s.filled += 1
        took = cost.step(rows, prefilled)
        if queue:
            waited += took
            live_time += took * sum(s.filled for s in seats if not s.done)
            reserved_time += took * memory.reserved
            seat_time += took * len(seats)
        now += took
        steps += 1
        prompt_work += prefilled
        for s in decoding + ending:
            s.produced += 1
            s.times.append(now)
            if s.produced == s.request.output:
                finish(s)

    tokens = sum(s.produced for s in sequences)
    span = now - min(s.arrival for s in sequences)
    gaps = [b - a for s in sequences for a, b in zip(s.times, s.times[1:], strict=False)]
    rates = [(len(s.times) - 1) / (s.times[-1] - s.times[0]) for s in sequences if len(s.times) > 1]
    return {
        "requests": len(sequences),
        "output_tokens": tokens,
        "makespan_s": span,
        "output_tps": tokens / span,
        "ttft_s": summarize(s.times[0] - s.arrival for s in sequences),
        "gap_s": summarize(gaps),
        "stream_tps": summarize(rates),
        "steps": steps,
        "preemptions": preemptions,
        "reprocessed_tokens": reprocessed,
        "prompt_tokens_processed": prompt_work,
        "no_hole_refusals": memory.no_hole,
        "queued_s": waited,
        "live_share": live_time / waited / memory.capacity if waited else None,
        "reserved_share": reserved_time / waited / memory.capacity if waited else None,
        "mean_sequences": seat_time / waited if waited else None,
    }


# ---------------------------------------------------------------- workloads


def closed_loop(clients: int, each: int, prompt: int, output: int) -> list[Request]:
    """Day 7's load: every client sends its next request when its last one ends."""
    out = []
    for turn in range(each):
        for c in range(clients):
            before = None if turn == 0 else (turn - 1) * clients + c
            out.append(Request(0.0, prompt, output, output, before))
    return out


def mixed_trace(
    count: int, rate: float | None, seed: int, *, prompt_mean: float, output_mean: float
) -> list[Request]:
    """`count` requests with varied lengths. The means are Day 7's request; the shapes are ASSUMED:
    log-normal prompts (sigma 0.6, 16 to 512 tokens) and exponential replies (1 to 512 tokens),
    every client allowing 512. `rate` is requests per second (Poisson), or None for all at once.
    Lengths do not depend on the rate."""
    lengths, gaps = random.Random(seed), random.Random(seed + 10_000)
    mu_factor = 2.718281828459045 ** (-(0.6**2) / 2)  # median over mean of that log-normal
    now, out = 0.0, []
    for _ in range(count):
        prompt = round(prompt_mean * mu_factor * lengths.lognormvariate(0.0, 0.6))
        reply = round(lengths.expovariate(1 / output_mean))
        if rate is not None:
            now += gaps.expovariate(rate)
        out.append(Request(now, min(512, max(16, prompt)), min(512, max(1, reply)), 512))
    return out


def over_seeds(rows: Sequence[Mapping], read) -> dict:
    values = [read(r) for r in rows]
    return {"median": percentile(values, 50), "min": min(values), "max": max(values)}
