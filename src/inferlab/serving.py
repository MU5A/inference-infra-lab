"""Day 7: the engine settings, a wave model of batching, and the predictions.

The predictions were committed before any Day 7 timing. What was known then: Day 1 and Day 6's
single-stream figures for the Day 1 file (so the wave model's two inputs), and, from a smoke test
whose timings were hidden, that Ollama 0.32.5 starts its own copy of llama-server with one slot
unless told otherwise. So prediction 8 is a guess about size, not about direction.

Attempt 1 was rejected because the machine slowed under it (results/rejected/README.md). For attempt
2 the levels were made shorter (4, 4, 8, 16 and 32 requests instead of 8, 8, 12, 24 and 48), each
level got its own rest and its own decode probes, and a figure with a probe that drifted became
unstable. The predictions, their limits, the levels and the configurations did not change, but
attempt 1's figures had been seen, so the predictions were no longer blind for attempt 2.

Wave model (label S). C clients at C or more slots move in step: their C prompts are processed,
one after another as far as cost goes, then all C decode together. With P prompt tokens, N output
tokens, single-stream decode rate d and prefill rate p (both from Day 6),

    one decode step for C streams = 1/d + (C - 1)/p
    throughput = C * N / (C * P / p + N * step)

It says the first stream pays for reading the weights and every further one pays only compute.

1.  One slot: 16 clients get within 10% of the throughput of 1 client.
2.  One slot: median time to first token at 16 clients is at least 50 times that at 1.
3.  16 slots: 16 clients get at least 3 times the throughput of 1 client.
4.  The wave model is within 30% of every llama.cpp level with 4 or 16 slots and no more clients
    than slots.
5.  16 slots: each stream at 16 clients decodes at 0.3 to 0.7 of the speed of a lone stream.
6.  Idle slots cost nothing: 1 client gets within 10% on 16 slots of what it gets on 1.
7.  Same file, 16 slots, 16 clients: Ollama is within 20% of llama.cpp.
8.  Ollama as installed: 16 clients get less than 1.3 times the throughput of 1 client.
9.  1 client: the MLX server is faster than llama.cpp with the Day 1 file.
10. MLX server: 16 clients get at least 3 times the throughput of 1 client.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .stats import coefficient_of_variation, percentile

STABLE_CV = 0.10
CLIENTS = (1, 2, 4, 8, 16)
MAX_TOKENS = 128

L1, L4, L16 = "llama.cpp, 1 slot", "llama.cpp, 4 slots", "llama.cpp, 16 slots"
LO = "llama.cpp, 16 slots, Ollama's file"
OD, O16 = "Ollama, as installed", "Ollama, 16 slots"
MX = "MLX server"

CONFIGS: dict[str, dict] = {
    L1: {"engine": "llama.cpp", "slots": 1, "model": "gguf"},
    L4: {"engine": "llama.cpp", "slots": 4, "model": "gguf"},
    L16: {"engine": "llama.cpp", "slots": 16, "model": "gguf"},
    LO: {"engine": "llama.cpp", "slots": 16, "model": "ollama_blob"},
    OD: {"engine": "ollama", "slots": None, "model": "ollama_blob"},
    O16: {"engine": "ollama", "slots": 16, "model": "ollama_blob"},
    MX: {"engine": "mlx", "slots": None, "model": "mlx"},
}


def requests_per_client(clients: int) -> int:
    return max(2, 4 // clients)


def level_order(round_number: int) -> list[int]:
    """Up, down, then mixed, so that warming up cannot always land on the same level."""
    return [list(CLIENTS), list(reversed(CLIENTS)), [4, 16, 1, 8, 2]][round_number % 3]


def config_order(round_number: int) -> list[str]:
    names = list(CONFIGS)
    shift = 3 * round_number % len(names)
    return names[shift:] + names[:shift]


def wave_throughput(
    clients: int, prompt_tokens: float, output_tokens: int, decode_tps: float, prefill_tps: float
) -> float:
    if clients < 1 or min(prompt_tokens, output_tokens, decode_tps, prefill_tps) <= 0:
        raise ValueError("the wave model needs at least one client and positive rates")
    step = 1 / decode_tps + (clients - 1) / prefill_tps
    return clients * output_tokens / (clients * prompt_tokens / prefill_tps + output_tokens * step)


def across_runs(values: Sequence[float]) -> dict:
    """Median and range over independent server processes. Fewer than three is never stable."""
    cv = coefficient_of_variation(values)
    return {
        "median": percentile(values, 50),
        "min": min(values),
        "max": max(values),
        "cv": cv,
        "runs": len(values),
        "stable": len(values) >= 3 and cv is not None and cv <= STABLE_CV,
    }


PREDICTIONS = {
    "1": "One slot: 16 clients get within 10% of the throughput of 1",
    "2": "One slot: time to first token at 16 clients is at least 50x that at 1",
    "3": "16 slots: 16 clients get at least 3x the throughput of 1",
    "4": "The wave model is within 30% at every level with no more clients than slots",
    "5": "16 slots: a stream at 16 clients decodes at 0.3 to 0.7 of a lone stream's speed",
    "6": "1 client gets within 10% on 16 slots of what it gets on 1 slot",
    "7": "Same file, 16 slots, 16 clients: Ollama within 20% of llama.cpp",
    "8": "Ollama as installed: 16 clients get less than 1.3x the throughput of 1",
    "9": "1 client: the MLX server is faster than llama.cpp with the Day 1 file",
    "10": "MLX server: 16 clients get at least 3x the throughput of 1",
}

# Which figures each prediction rests on. One that did not repeat judges nothing.
Key = tuple[str, int, str]
NEEDS: dict[str, list[Key]] = {
    "1": [(L1, 1, "output_tps"), (L1, 16, "output_tps")],
    "2": [(L1, 1, "ttft_s"), (L1, 16, "ttft_s")],
    "3": [(L16, 1, "output_tps"), (L16, 16, "output_tps")],
    "4": [(c, n, "output_tps") for c, s in ((L4, 4), (L16, 16)) for n in CLIENTS if n <= s],
    "5": [(L16, 1, "stream_tps"), (L16, 16, "stream_tps")],
    "6": [(L1, 1, "output_tps"), (L16, 1, "output_tps")],
    "7": [(LO, 16, "output_tps"), (O16, 16, "output_tps")],
    "8": [(OD, 1, "output_tps"), (OD, 16, "output_tps")],
    "9": [(L1, 1, "output_tps"), (MX, 1, "output_tps")],
    "10": [(MX, 1, "output_tps"), (MX, 16, "output_tps")],
}


def _between(label: str, value: float, low: float, high: float) -> list[str]:
    if low <= value <= high:
        return []
    limits = f"at least {low:g}" if high == float("inf") else f"{low:g} to {high:g}"
    return [f"{label} was {value:.2f}, predicted {limits}"]


def judge(figures: Mapping[Key, Mapping], model: Mapping[tuple[str, int], float]) -> list[dict]:
    """A verdict per prediction. `figures` are across_runs() results, `model` the wave model's."""
    inf = float("inf")

    def ratio(n: str) -> float:
        first, second = NEEDS[n]
        return figures[second]["median"] / figures[first]["median"]

    def wave() -> list[str]:
        out = []
        for config, clients, metric in NEEDS["4"]:
            measured = figures[(config, clients, metric)]["median"] / model[(config, clients)]
            out += _between(f"{config}, {clients} clients: measured / model", measured, 0.7, 1.3)
        return out

    checks = {
        "1": lambda: _between("the ratio", ratio("1"), 0.9, 1.1),
        "2": lambda: _between("the ratio", ratio("2"), 50, inf),
        "3": lambda: _between("the ratio", ratio("3"), 3, inf),
        "4": wave,
        "5": lambda: _between("the ratio", ratio("5"), 0.3, 0.7),
        "6": lambda: _between("the ratio", ratio("6"), 0.9, 1.1),
        "7": lambda: _between("Ollama / llama.cpp", ratio("7"), 0.8, 1.2),
        "8": lambda: _between("the ratio", ratio("8"), 0, 1.3),
        "9": lambda: _between("MLX / llama.cpp", ratio("9"), 1, inf),
        "10": lambda: _between("the ratio", ratio("10"), 3, inf),
    }
    verdicts = []
    for number, text in PREDICTIONS.items():
        shaky = [
            f"not judged: {c}, {n} clients, {m} did not repeat within {STABLE_CV:.0%}"
            for c, n, m in NEEDS[number]
            if not figures[(c, n, m)]["stable"]
        ]
        found = shaky or checks[number]()
        verdicts.append(
            {
                "number": number,
                "prediction": text,
                "outcome": "not judged" if shaky else "failed" if found else "held",
                "failures": found,
            }
        )
    return verdicts
