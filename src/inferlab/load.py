"""A closed-loop load generator: N clients, each sending its next request when its last one ends.

Every request carries a different prompt from its first user token on, so a server's prefix cache
can reuse nothing but the chat template. Throughput is output tokens, as counted by the server,
divided by the time from the first request sent to the last response finished. A level therefore
includes its own ramp-down, when some clients have finished and others have not.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence

from .client import StreamResult, metrics
from .stats import summarize

STATEMENTS = 6
UNITS = ("layer", "head", "token", "batch", "request", "block", "slot", "queue")

Send = Callable[[dict], StreamResult]


def prompt(number: int) -> str:
    """Prompt `number`: synthetic, about 250 tokens, and different from every other from its start.
    It asks for a long answer, so that a short token limit is what ends the reply."""
    lines = [
        f"In log {number}, observation {i}: when the {UNITS[(number + i) % 8]} count is "
        f"{(number * 7 + i * 13) % 61 + 3} and the {UNITS[(number + 3 * i + 1) % 8]} count is "
        f"{(number * 11 + i * 5) % 53 + 2}, the measured latency was "
        f"{(number * 13 + i * 17) % 89 + 10} milliseconds."
        for i in range(1, STATEMENTS + 1)
    ]
    return (
        f"{number} is the number of this log.\n"
        + "\n".join(lines)
        + "\nWrite a long essay of at least 800 words that discusses every observation in turn."
    )


def payload(model: str, number: int, max_tokens: int, extra: Mapping | None = None) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt(number)}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        **(extra or {}),
    }


def run_level(senders: Sequence[Send], work: Sequence[Sequence[dict]]) -> dict:
    """Client i sends the payloads in work[i] one after another; all clients start together."""
    if not senders or len(senders) != len(work):
        raise ValueError("one list of payloads is needed for each client")
    results: list[list[StreamResult]] = [[] for _ in senders]
    barrier = threading.Barrier(len(senders))

    def client(i: int) -> None:
        barrier.wait()
        for body in work[i]:
            results[i].append(senders[i](body))

    threads = [threading.Thread(target=client, args=(i,)) for i in range(len(senders))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    flat = [r for series in results for r in series]
    if len(flat) != sum(len(w) for w in work):
        raise RuntimeError("a client thread died before it had sent all its requests")
    return summarize_level(flat, clients=len(senders))


def summarize_level(results: Sequence[StreamResult], clients: int) -> dict:
    rows = [metrics(r) for r in results]
    ok = [r for r in rows if r["error"] is None and r["ttft_s"] is not None]
    wall = (max(r.end_ns for r in results) - min(r.start_ns for r in results)) / 1e9
    tokens = sum(r["completion_tokens"] for r in ok)
    return {
        "clients": clients,
        "requests": len(rows),
        "failed": len(rows) - len(ok),
        "errors": sorted({r["error"] for r in rows if r["error"]}),
        "wall_s": wall,
        "output_tokens": tokens,
        "output_tps": tokens / wall,
        "tokens_per_reply": sorted({r["completion_tokens"] for r in ok}),
        "token_counts_estimated": any(r["tokens_estimated"] for r in ok),
        "finish_reasons": sorted({str(r["finish_reason"]) for r in ok}),
        "prompt_tokens": summarize(r["prompt_tokens"] for r in ok if r["prompt_tokens"]),
        "max_cached_tokens": max((r["cached_tokens"] or 0 for r in ok), default=0),
        "max_unseen_tokens": max((r["unseen_tokens"] or 0 for r in ok), default=0),
        "ttft_s": summarize(r["ttft_s"] for r in ok),
        "itl_s": summarize(g for r in ok for g in r["itl_s"]),
        "stream_tps": summarize(r["decode_tps"] for r in ok if r["decode_tps"] is not None),
    }


def problems(level: Mapping, max_tokens: int) -> list[str]:
    """Reasons a level's throughput is not comparable with the others. Empty means it is."""
    out = []
    if level["failed"]:
        out.append(f"{level['failed']} of {level['requests']} requests failed: {level['errors']}")
    if level["tokens_per_reply"] != [max_tokens]:
        out.append(f"replies were not all {max_tokens} tokens: {level['tokens_per_reply']}")
    if level["token_counts_estimated"]:
        out.append("the server did not report its token counts")
    return out
