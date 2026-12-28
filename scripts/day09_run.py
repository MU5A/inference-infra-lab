"""Day 9 measurements: llama.cpp's constrained decoding, validity and speed.

validity  three server processes; each answers 60 reports asked in two ways under three constraints
speed     three server processes; six conditions of one greedy stream, up to 256 tokens
forced    one server process, untimed: the same requests with log probabilities, to count tokens
          that were not the model's first choice
fence     three server processes, untimed: what the server generated under a schema against what it
          returned, and the same schema as a plain grammar. Added after the other results were seen

Every condition of `validity` and `speed` is bracketed by a rest, Day 1's decode probe and the CPU
neighbour sampler, and the order of conditions changes by round. Nothing is retried: a refused or
failed step ends the run with status 1, keeping what was measured in a .partial.json file.

`--smoke` checks that every request is accepted, on task numbers the study does not use, and prints
no reply, validity or timing.

usage: python scripts/day09_run.py --out days/09-constrained-decoding/results --phase NAME
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import day01_followup as gate
import httpx
from day06_run import ROOT, machine_state, now, probed
from day07_run import GGUF, PORT, start, stop

from inferlab import constrain_study as study
from inferlab import env, load, runner
from inferlab import extraction as ex
from inferlab.client import metrics, stream_chat
from inferlab.watch import wait_quiet

SERVER = {"engine": "llama.cpp", "slots": 1, "model": "gguf"}
URL = f"http://127.0.0.1:{PORT}"
FIRST_TASK = 100
SMOKE_TASK = 9000


def body(prompt: str, limit: int, constraint: dict) -> dict:
    return {
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": limit,
        "temperature": 0.0,
        "cache_prompt": False,
        **constraint,
    }


def extraction_body(number: int, style: str, constraint: str) -> dict:
    fields = study.validity_constraint(constraint)
    return body(ex.prompt(number, style), study.REPLY_LIMIT, fields)


def speed_body(name: str, number: int) -> dict:
    if name in (study.RECORDS, study.RECORDS_SCHEMA):
        prompt = study.RECORDS_PROMPT.format(number=number)
    else:
        prompt = load.prompt(number)
    return body(prompt, study.SPEED_TOKENS, study.speed_constraint(name))


def checked(result) -> dict:
    row = metrics(result)
    if row["error"] or row["tokens_estimated"] or not row["completion_tokens"]:
        raise RuntimeError(f"a request failed: {row['error']}")
    if row["cached_tokens"]:
        raise RuntimeError("the prompt cache was used")
    return row


def answer_reports(send, style: str, constraint: str) -> dict:
    replies = []
    for number in range(FIRST_TASK, FIRST_TASK + study.TASKS):
        result = send(extraction_body(number, style, constraint))
        row = checked(result)
        replies.append(
            {
                "task": number,
                "text": result.text,
                "tokens": row["completion_tokens"],
                "prompt_tokens": row["prompt_tokens"],
                "finish_reason": row["finish_reason"],
            }
        )
    return {"replies": replies}


def time_condition(send, name: str) -> dict:
    """The decode rate is the server's own, because its stream holds text back under a response
    format. Day 1 found the two within 0.1% of each other without one."""
    checked(send(speed_body(name, 1)))  # the warm-up
    requests = []
    for number in range(2, 2 + study.SPEED_REQUESTS):
        result = send(speed_body(name, number))
        row = checked(result)
        if row["completion_tokens"] < study.LEAST_TOKENS:
            raise RuntimeError(f"{name}: a reply of only {row['completion_tokens']} tokens")
        requests.append(
            {
                "decode_tps": row["server_predicted_tps"],
                "client_tps": row["decode_tps_usage"],
                "ttft_s": row["ttft_s"],
                "tokens": row["completion_tokens"],
                "prompt_tokens": row["prompt_tokens"],
                "finish_reason": row["finish_reason"],
                "text_sha256": hashlib.sha256(result.text.encode()).hexdigest(),
            }
        )
    return {"requests": requests}


def rounds(out: Path, name: str, names: list, step, args) -> dict:
    data: dict = {"machine_before": machine_state(), "rest_s": args.rest, "rounds": []}
    logs = ROOT / "scratch" / "day09"
    logs.mkdir(parents=True, exist_ok=True)
    key = "cells" if name == "validity" else "conditions"
    for round_number in range(study.ROUNDS):
        order = study.rotated(names, round_number)
        record: dict = {"round": round_number, "order": [_label(n) for n in order], key: {}}
        server = start(SERVER, logs / f"{name}_{round_number}.log")
        send, client = runner.http_sender(URL)
        try:
            for item in order:
                time.sleep(args.rest)
                result, gates = probed(lambda send=send, item=item: step(send, item), args.wait)
                record[key][_label(item)] = result | gates
                drift = " DRIFT" if gates["probe"]["drift"] else ""
                print(f"{now()} round {round_number} {_label(item)} done{drift}", flush=True)
        finally:
            client.close()
            stop(server)
        data["rounds"].append(record)
        (out / f"{name}.partial.json").write_text(json.dumps(data) + "\n")
    data["machine_after"] = machine_state()
    return data


def _label(item) -> str:
    return item if isinstance(item, str) else " | ".join(item)


def plain_reply(client: httpx.Client, request: dict) -> tuple[dict, int, int]:
    """Not streamed: with a response format the stream holds some tokens back without an entry."""
    fields = {"logprobs": True, "top_logprobs": 1, "stream": False}
    response = client.post(f"{URL}/v1/chat/completions", json=request | fields)
    if response.status_code != 200:
        raise RuntimeError(f"a request failed: http {response.status_code}")
    reply = response.json()
    forced, total = study.forced_tokens([reply])
    if total != reply["usage"]["completion_tokens"]:
        raise RuntimeError(f"{total} log probabilities for {reply['usage']} tokens")
    return reply["choices"][0], forced, total


def count_forced(client: httpx.Client, request: dict) -> tuple[int, int]:
    return plain_reply(client, request)[1:]


def phase_fence() -> dict:
    """What was generated, token by token, against the text the server returned."""
    out: dict = {"rounds": []}
    for round_number in range(study.ROUNDS):
        record: dict = {name: [] for name in study.rotated(list(study.FENCE), round_number)}
        server = start(SERVER, ROOT / "scratch" / "day09" / f"fence_{round_number}.log")
        try:
            with httpx.Client(timeout=120) as client:
                for name, number in (
                    (n, t) for n in record for t in range(FIRST_TASK, FIRST_TASK + study.TASKS)
                ):
                    request = body(ex.prompt(number, "asked"), study.REPLY_LIMIT, study.FENCE[name])
                    choice, forced, tokens = plain_reply(client, request)
                    entries = choice["logprobs"]["content"]
                    record[name].append(
                        {
                            "task": number,
                            "text": choice["message"]["content"],
                            "generated": "".join(e["token"] for e in entries),
                            "forced": forced,
                            "tokens": tokens,
                        }
                    )
        finally:
            stop(server)
        out["rounds"].append(record)
        print(f"{now()} fence round {round_number} done", flush=True)
    return out


def phase_forced() -> dict:
    logs = ROOT / "scratch" / "day09"
    logs.mkdir(parents=True, exist_ok=True)
    out: dict = {"validity": {}, "speed": {}}
    server = start(SERVER, logs / "forced.log")
    try:
        with httpx.Client(timeout=120) as client:
            for style in ex.STYLES:
                for constraint in study.CONSTRAINTS:
                    counts = [
                        count_forced(client, extraction_body(n, style, constraint))
                        for n in range(FIRST_TASK, FIRST_TASK + study.TASKS)
                    ]
                    out["validity"][f"{style} | {constraint}"] = {
                        "forced": sum(f for f, _ in counts),
                        "tokens": sum(t for _, t in counts),
                        "replies_with_none": sum(f == 0 for f, _ in counts),
                    }
            for name in study.SPEED:
                counts = [
                    count_forced(client, speed_body(name, n))
                    for n in range(2, 2 + study.SPEED_REQUESTS)
                ]
                out["speed"][name] = {
                    "forced": sum(f for f, _ in counts),
                    "tokens": sum(t for _, t in counts),
                }
    finally:
        stop(server)
    return out


def smoke() -> None:
    logs = ROOT / "scratch" / "day09"
    logs.mkdir(parents=True, exist_ok=True)
    server = start(SERVER, logs / "smoke.log")
    try:
        with httpx.Client(timeout=120) as client:
            for style in ex.STYLES:
                sizes = set()
                for constraint in study.CONSTRAINTS:
                    request = extraction_body(SMOKE_TASK, style, constraint)
                    sizes.add(checked(stream_chat(client, URL, request))["prompt_tokens"])
                    count_forced(client, request)
                print(f"{style}: accepted; the constraint leaves the prompt alone: "
                      f"{len(sizes) == 1}")  # fmt: skip
            for name in study.SPEED:
                request = speed_body(name, SMOKE_TASK) | {"max_tokens": 16}
                count_forced(client, request)
                print(f"{name}: accepted")
    finally:
        stop(server)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--phase", choices=("validity", "speed", "forced", "fence"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rest", type=float, default=20.0, help="seconds before each condition")
    parser.add_argument("--wait", type=float, default=600.0, help="longest wait for the probe")
    args = parser.parse_args()
    if args.smoke:
        smoke()
        return 0
    if not args.out or not args.phase:
        parser.error("--out and --phase are needed")
    if "AC Power" not in (env.power_source() or ""):
        print("refusing: not on AC power", file=sys.stderr)
        return 3
    busy = wait_quiet(300)
    if busy:
        print(f"refusing: {'; '.join(busy)}", file=sys.stderr)
        return 3
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    try:
        if args.phase == "validity":
            data = rounds(out, "validity", study.CELLS, lambda s, c: answer_reports(s, *c), args)
        elif args.phase == "speed":
            data = rounds(out, "speed", list(study.SPEED), time_condition, args)
        elif args.phase == "fence":
            data = phase_fence()
        else:
            data = phase_forced()
    except (gate.Refused, RuntimeError, ValueError) as why:
        print(f"FAILED {args.phase}: {why}", file=sys.stderr)
        return 1
    data["environment"] = env.describe(GGUF, ROOT / "third_party" / "llama.cpp")
    (out / f"{args.phase}.json").write_text(json.dumps(data) + "\n")
    (out / f"{args.phase}.partial.json").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
