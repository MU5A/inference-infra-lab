"""Day 8 (label S): the experiments, the ten predictions and the tables.

The predictions were committed before the simulator was run on any Day 7 level or on any mixed
trace. They were not made in ignorance: Day 7's measurements were known, the three cost constants
had been worked out by hand, and 1 to 5, 7 and 8 rest on hand estimates made with them.

Replay. The cost constants come from llama.cpp with 16 slots at 1, 2 and 4 clients. The simulator
is then compared with the four steady llama.cpp levels that were NOT used to set them (HELD_OUT).

1.  Held-out levels: simulated throughput is within 15% of the measured one at all four.
2.  Held-out levels: simulated median time to first token is within a factor of 2 at all four.

Backlog. 400 requests of varied length, all waiting from the start, 4,096 cells of cache and at
most 16 sequences, five seeds. Every statement must hold for every seed.

3.  Continuous batching gives at least 1.5 times static batching's throughput, both on fixed slots.
4.  Paged memory gives at least 1.25 times the throughput of fixed slots, both continuous.
5.  While requests wait, fixed slots hold tokens in at most 50% of the memory and paged memory in
    at least 85%.
6.  First-fit regions land between fixed slots and paged memory in throughput, and refuse at least
    one request that would have fitted had the free memory been in one piece.
7.  Blocks of 16 cells are within 3% of blocks of 1, and blocks of 256 lose at least 5% to 16.
8.  With paged memory, tokens processed again after a preemption are at most 10% of all prompt work.

Arrivals. The same requests arriving at random at a set mean rate.

9.  At 2 requests a second, static batching's p95 time to first token is at least 5 times that of
    continuous batching on the same slots.
10. The cost of mixing: in the backlog, the p99 gap between two tokens of a stream is at least 5
    times longer with continuous batching than with static batching, on the same slots.

Added after those were judged, to find out why prediction 7 failed: the same backlog with the room
kept free for running sequences set in cells instead of blocks (HEADROOMS). No prediction covers it.
"""

from __future__ import annotations

from collections.abc import Mapping

from . import serving as sv
from .batching import Cost, closed_loop, fit, mixed_trace, over_seeds, simulate
from .decode_report import md
from .kvalloc import FirstFit, FixedSlots, Paged

FIT_LEVELS = (1, 2, 4)
HELD_OUT = ((sv.L1, 16), (sv.L4, 2), (sv.L4, 8), (sv.L16, 16))
SLOT = 1024  # Day 7's context per slot, and the longest a request here can get
CAPACITY = 4096
MAX_SEQUENCES = 16  # Day 7 measured no more, so the cost line is not used beyond it
COUNT = 400
SEEDS = (1, 2, 3, 4, 5)
RATES = (1.0, 1.5, 2.0, 2.5, 3.0)
BLOCKS = (1, 16, 64, 256)
HEADROOMS = (0, 16, 64)  # cells kept free for each running sequence

STATIC, SLOTS = "Static, fixed slots", "Continuous, fixed slots"
REGIONS, PAGED = "Continuous, first-fit regions", "Continuous, paged (16)"
POLICIES = {
    STATIC: (lambda: FixedSlots(CAPACITY, SLOT), True),
    SLOTS: (lambda: FixedSlots(CAPACITY, SLOT), False),
    REGIONS: (lambda: FirstFit(CAPACITY), False),
    PAGED: (lambda: Paged(CAPACITY, 16), False),
}


def calibrate(day7: Mapping, prompt_tokens: float) -> Cost:
    c = day7["configs"][sv.L16]
    used = [c["stream_tps"][str(n)] for n in FIT_LEVELS] + [c["ttft_s"]["1"]]
    if not all(f["stable"] for f in used):
        raise ValueError("a Day 7 figure used for the calibration did not repeat")
    return fit(
        {n: c["stream_tps"][str(n)]["median"] for n in FIT_LEVELS},
        c["ttft_s"]["1"]["median"],
        prompt_tokens,
    )


def replay(day7: Mapping, cost: Cost, prompt_tokens: int) -> list[dict]:
    """Every llama.cpp level of Day 7 with its Day 1 file, simulated with Day 7's own load."""
    rows = []
    for config in (sv.L1, sv.L4, sv.L16):
        slots = sv.CONFIGS[config]["slots"]
        for n in sv.CLIENTS:
            load = closed_loop(n, sv.requests_per_client(n), prompt_tokens, sv.MAX_TOKENS)
            r = simulate(load, FixedSlots(slots * SLOT, SLOT), cost, max_sequences=slots)
            measured = {m: day7["configs"][config][m][str(n)] for m in ("output_tps", "ttft_s")}
            simulated = {"output_tps": r["output_tps"], "ttft_s": r["ttft_s"]["median"]}
            fitted = config == sv.L16 and n in FIT_LEVELS
            rows.append(
                {
                    "config": config,
                    "clients": n,
                    "role": "fitted" if fitted else "held out",
                    "simulated": simulated,
                    "measured": {m: f["median"] for m, f in measured.items()},
                    "stable": {m: f["stable"] for m, f in measured.items()},
                    "ratio": {m: simulated[m] / f["median"] for m, f in measured.items()},
                }
            )
    return rows


def run(day7: Mapping, prompt_tokens: int, seeds=SEEDS, rates=RATES) -> dict:
    cost = calibrate(day7, prompt_tokens)

    def trace(rate: float | None, seed: int):
        return mixed_trace(COUNT, rate, seed, prompt_mean=prompt_tokens, output_mean=sv.MAX_TOKENS)

    def cell(name: str, rate: float | None, seed: int) -> dict:
        memory, static = POLICIES[name]
        return {"seed": seed} | simulate(
            trace(rate, seed), memory(), cost, max_sequences=MAX_SEQUENCES, static=static
        )

    def paged(block: int, seed: int, headroom: int | None = None) -> dict:
        return {"seed": seed} | simulate(
            trace(None, seed),
            Paged(CAPACITY, block),
            cost,
            max_sequences=MAX_SEQUENCES,
            headroom=headroom,
        )

    return {
        "prompt_tokens": prompt_tokens,
        "cost": vars(cost),
        "settings": {
            "capacity": CAPACITY,
            "slot": SLOT,
            "max_sequences": MAX_SEQUENCES,
            "requests": COUNT,
            "seeds": list(seeds),
        },
        "traces": {
            str(s): {
                "prompt_mean": sum(r.prompt for r in trace(None, s)) / COUNT,
                "output_mean": sum(r.output for r in trace(None, s)) / COUNT,
            }
            for s in seeds
        },
        "replay": replay(day7, cost, prompt_tokens),
        "backlog": {name: [cell(name, None, s) for s in seeds] for name in POLICIES},
        "blocks": {str(b): [paged(b, s) for s in seeds] for b in BLOCKS},
        "headroom": {
            str(b): {str(h): [paged(b, s, h) for s in seeds] for h in HEADROOMS} for b in BLOCKS[:3]
        },
        "arrivals": {
            name: {str(rate): [cell(name, rate, s) for s in seeds] for rate in rates}
            for name in POLICIES
        },
    }


# ------------------------------------------------------------- the predictions

PREDICTIONS = {
    "1": "Held-out levels: simulated throughput within 15% of measured",
    "2": "Held-out levels: simulated median time to first token within a factor of 2",
    "3": "Backlog: continuous at least 1.5x static, on the same slots",
    "4": "Backlog: paged at least 1.25x fixed slots",
    "5": "Backlog: tokens fill at most 50% of memory with slots, at least 85% with pages",
    "6": "Backlog: first-fit between slots and pages, with at least one refusal for want of a hole",
    "7": "Blocks of 16 within 3% of blocks of 1; blocks of 256 lose at least 5% to 16",
    "8": "Paged: reprocessed tokens at most 10% of all prompt work",
    "9": "2 requests a second: static's p95 first token at least 5x continuous, on the same slots",
    "10": "Backlog: p99 token gap at least 5x longer with continuous than static, same slots",
}


def _tps(row: Mapping) -> float:
    return row["output_tps"]


def _check(label: str, values: list[float], low: float, high: float) -> dict:
    limits = f"at least {low:g}" if high == float("inf") else f"{low:g} to {high:g}"
    ends = [f"{v:,.0f}" if v >= 1000 else f"{v:.3g}" for v in (min(values), max(values))]
    return {
        "ok": all(low <= v <= high for v in values),
        "text": f"{label}: {ends[0]} to {ends[1]} (predicted {limits})",
    }


def judge(data: Mapping) -> list[dict]:
    inf = float("inf")
    backlog, blocks = data["backlog"], data["blocks"]
    held = [r for r in data["replay"] if (r["config"], r["clients"]) in HELD_OUT]
    if len(held) != len(HELD_OUT) or not all(all(r["stable"].values()) for r in held):
        raise ValueError("the held-out levels must be the four steady ones")

    def ratios(top: list, bottom: list, read=_tps) -> list[float]:
        return [read(a) / read(b) for a, b in zip(top, bottom, strict=True)]

    def share(name: str) -> list[float]:
        return [r["live_share"] for r in backlog[name]]

    at_two = {n: data["arrivals"][n]["2.0"] for n in (STATIC, SLOTS)}
    ttft_p95, gap_p99 = (lambda r: r["ttft_s"]["p95"]), (lambda r: r["gap_s"]["p99"])
    repeated = [r["reprocessed_tokens"] / r["prompt_tokens_processed"] for r in backlog[PAGED]]
    refused = [r["no_hole_refusals"] for r in backlog[REGIONS]]
    checks = {
        "1": [_check("simulated / measured", [r["ratio"]["output_tps"] for r in held], 0.85, 1.15)],
        "2": [_check("simulated / measured", [r["ratio"]["ttft_s"] for r in held], 0.5, 2)],
        "3": [_check("continuous / static", ratios(backlog[SLOTS], backlog[STATIC]), 1.5, inf)],
        "4": [_check("paged / slots", ratios(backlog[PAGED], backlog[SLOTS]), 1.25, inf)],
        "5": [
            _check("share with slots", share(SLOTS), 0, 0.5),
            _check("share with pages", share(PAGED), 0.85, 1),
        ],
        "6": [
            _check("first-fit / slots", ratios(backlog[REGIONS], backlog[SLOTS]), 1, inf),
            _check("first-fit / paged", ratios(backlog[REGIONS], backlog[PAGED]), 0, 1),
            _check("refused tries, one per step", refused, 1, inf),
        ],
        "7": [
            _check("16 / 1", ratios(blocks["16"], blocks["1"]), 0.97, 1.03),
            _check("256 / 16", ratios(blocks["256"], blocks["16"]), 0, 0.95),
        ],
        "8": [_check("repeated share", repeated, 0, 0.1)],
        "9": [_check("static / continuous", ratios(*at_two.values(), ttft_p95), 5, inf)],
        "10": [
            _check("continuous / static", ratios(backlog[SLOTS], backlog[STATIC], gap_p99), 5, inf)
        ],
    }
    return [
        {
            "number": n,
            "prediction": text,
            "outcome": "held" if all(c["ok"] for c in checks[n]) else "failed",
            "checks": checks[n],
        }
        for n, text in PREDICTIONS.items()
    ]


# --------------------------------------------------------------------- tables


def _range(rows: list, read, digits: int = 0, scale: float = 1) -> str:
    s = over_seeds(rows, read)
    low, mid, high = (f"{s[k] * scale:.{digits}f}" for k in ("min", "median", "max"))
    return f"{mid} ({low} to {high})"


def cost_table(data: Mapping) -> str:
    c = data["cost"]
    return md(
        ["Part of a step", "Cost"],
        [
            ("Any step at all", f"{c['base'] * 1e3:.2f} ms"),
            ("Each sequence that gets a token", f"{c['per_sequence'] * 1e3:.3f} ms"),
            ("Each prompt token", f"{c['per_prompt_token'] * 1e3:.4f} ms"),
        ],
    )


def replay_table(data: Mapping) -> str:
    def cells(r: Mapping, metric: str, scale: float) -> list[str]:
        mark = "" if r["stable"][metric] else " (unstable)"
        return [
            f"{r['simulated'][metric] * scale:.0f}",
            f"{r['measured'][metric] * scale:.0f}{mark}",
            f"{r['ratio'][metric]:.2f}{mark}",
        ]

    rows = [
        [r["config"], r["clients"], r["role"], *cells(r, "output_tps", 1), *cells(r, "ttft_s", 1e3)]
        for r in data["replay"]
    ]
    headers = ["Day 7 configuration", "Clients", "Role", "Simulated tokens/s", "Measured", "Ratio"]
    return md([*headers, "Simulated first token (ms)", "Measured", "Ratio"], rows)


def backlog_table(data: Mapping) -> str:
    rows = [
        [
            name,
            _range(runs, _tps),
            _range(runs, lambda r: r["mean_sequences"], 1),
            _range(runs, lambda r: r["reserved_share"], 0, 100),
            _range(runs, lambda r: r["live_share"], 0, 100),
            _range(runs, lambda r: r["gap_s"]["median"], 1, 1e3),
            _range(runs, lambda r: r["gap_s"]["p99"], 0, 1e3),
        ]
        for name, runs in data["backlog"].items()
    ]
    headers = ["Policy", "Output tokens/s", "Sequences held", "Memory reserved (%)"]
    headers += ["Memory holding tokens (%)", "Median token gap (ms)", "p99 token gap (ms)"]
    return md(headers, rows)


def blocks_table(data: Mapping) -> str:
    rows = [
        [
            b,
            _range(runs, _tps),
            _range(runs, lambda r: r["live_share"], 0, 100),
            _range(runs, lambda r: r["preemptions"]),
            _range(runs, lambda r: r["reprocessed_tokens"] / r["prompt_tokens_processed"], 1, 100),
        ]
        for b, runs in data["blocks"].items()
    ]
    headers = ["Cells per block", "Output tokens/s", "Memory holding tokens (%)", "Preemptions"]
    return md([*headers, "Prompt work that was repeated (%)"], rows)


def headroom_table(data: Mapping) -> str:
    rows = [
        [
            block,
            headroom,
            _range(runs, _tps),
            _range(runs, lambda r: r["preemptions"]),
            _range(runs, lambda r: r["mean_sequences"], 1),
        ]
        for block, by in data["headroom"].items()
        for headroom, runs in by.items()
    ]
    headers = ["Cells per block", "Cells kept free per running sequence", "Output tokens/s"]
    return md([*headers, "Preemptions", "Sequences held"], rows)


def arrivals_table(data: Mapping) -> str:
    rates = [str(r) for r in RATES]
    rows = [
        [name, *(_range(by[r], lambda x: x["ttft_s"]["p95"], 1) for r in rates)]
        for name, by in data["arrivals"].items()
    ]
    return md(["Policy", *(f"{r} requests/s" for r in rates)], rows)


def verdict_table(verdicts: list[dict]) -> str:
    rows = [
        (v["number"], v["prediction"], v["outcome"], "; ".join(c["text"] for c in v["checks"]))
        for v in verdicts
    ]
    return md(["#", "Prediction", "Outcome", "Range over seeds or levels"], rows)


def render(data: Mapping, verdicts: list[dict]) -> str:
    return "\n\n".join(
        [
            "### The cost of one engine step, set from Day 7",
            cost_table(data),
            "### Day 7 replayed (simulated against measured)",
            replay_table(data),
            "### 400 waiting requests, 4,096 cells of cache: median (range) over five seeds",
            backlog_table(data),
            "### Block size, same backlog",
            blocks_table(data),
            "### p95 time to first token (s) when requests arrive at random",
            arrivals_table(data),
            "### The ten predictions",
            verdict_table(verdicts),
            "### Added afterwards: the same headroom at every block size",
            headroom_table(data),
        ]
    )
