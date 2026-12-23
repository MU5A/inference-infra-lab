"""Day 7 measurements: three serving engines under 1 to 16 closed-loop clients.

client  the load generator alone, against a fake server with known timing in another process
serve   three rounds; each round starts every configuration once as its own server process, warms it
        up, and runs the five client levels. The order of configurations and levels changes by
        round. Before each level comes a rest and Day 1's decode probe, which must pass; the probe
        is taken again right after it. (Attempt 1 rested and probed only around whole processes.)

Nothing is retried. A refused or failed step ends the run with status 1. Each finished server
process is written to serve.partial.json as it ends, so a failure keeps what was measured.

usage: python scripts/day07_run.py --out days/07-serving-engines/results --phase client|serve
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from importlib.metadata import version
from pathlib import Path

import day01_followup as gate
from day06_run import BIN, ROOT, machine_state, now, port_is_free, probed, write

from inferlab import env, load, runner, serving
from inferlab.watch import wait_quiet

PORT = 8097
CONTEXT_PER_SLOT = 1024
ROUNDS = 3
MIN_FREE_DISK = 3e9  # the machine wedges when its disk fills, so stop well before that
GGUF = ROOT / "models" / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
MLX_MODEL = ROOT / "models" / "mlx" / "Qwen2.5-0.5B-Instruct-4bit"
OLLAMA_TAG = "qwen2.5:0.5b"
OLLAMA_SHA = "c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515"
OLLAMA_BLOB = Path.home() / ".ollama" / "models" / "blobs" / f"sha256-{OLLAMA_SHA}"


def command(config: dict) -> tuple[list[str], dict[str, str], str, dict]:
    """The server's command line, its extra environment, the model name to ask for, and any extra
    request fields."""
    slots = config["slots"]
    if config["engine"] == "llama.cpp":
        path = GGUF if config["model"] == "gguf" else OLLAMA_BLOB
        cmd = [
            str(BIN / "llama-server"), "-m", str(path), "--host", "127.0.0.1", "--port", str(PORT),
            "-c", str(slots * CONTEXT_PER_SLOT), "-ngl", "99", "--parallel", str(slots),
            "--no-cache-prompt", "--cache-ram", "0",
        ]  # fmt: skip
        return cmd, {"DYLD_LIBRARY_PATH": str(BIN)}, "default", {"cache_prompt": False}
    if config["engine"] == "ollama":
        extra = {
            "OLLAMA_HOST": f"127.0.0.1:{PORT}",
            "OLLAMA_NO_CLOUD": "1",
            "OLLAMA_NOPRUNE": "1",
            "OLLAMA_CONTEXT_LENGTH": str(CONTEXT_PER_SLOT),
        }
        if slots is not None:
            extra["OLLAMA_NUM_PARALLEL"] = str(slots)
        return ["ollama", "serve"], extra, OLLAMA_TAG, {}
    cmd = [
        str(ROOT / ".venv" / "bin" / "mlx_lm.server"), "--model", str(MLX_MODEL),
        "--host", "127.0.0.1", "--port", str(PORT),
    ]  # fmt: skip
    return cmd, {"HF_HUB_OFFLINE": "1"}, "default_model", {}


def start(config: dict, log_path: Path) -> subprocess.Popen:
    if not port_is_free(PORT):
        raise RuntimeError(f"port {PORT} is in use")
    cmd, extra, _, _ = command(config)
    environment = {k: v for k, v in os.environ.items() if not k.startswith("OLLAMA_")}
    with log_path.open("w") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=log, env=environment | extra)
    url = f"http://127.0.0.1:{PORT}" + ("/" if config["engine"] == "ollama" else "/health")
    deadline = time.monotonic() + 120
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"the server exited {server.returncode} before it was ready")
        try:
            urllib.request.urlopen(url, timeout=1).read()
            return server
        except OSError:
            if time.monotonic() > deadline:
                stop(server)
                raise RuntimeError("the server was not ready in 120 s") from None
            time.sleep(0.25)


def stop(server: subprocess.Popen) -> None:
    if server.poll() is None:
        server.send_signal(signal.SIGINT)
        try:
            server.wait(30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def run_levels(
    url: str, model: str, extra: dict, order: list[int], first_number: int, bracket
) -> dict:
    """Warm up, then every client level, each inside `bracket(step)`, which rests and probes.
    Prompt numbers are never reused within a process."""
    number = first_number
    pairs = [runner.http_sender(url, timeout=300.0) for _ in range(max(serving.CLIENTS))]
    senders = [send for send, _ in pairs]

    def level(clients: int, each: int, tokens: int) -> dict:
        nonlocal number
        work = []
        for _ in range(clients):
            work.append([load.payload(model, number + i, tokens, extra) for i in range(each)])
            number += each
        result = load.run_level(senders[:clients], work)
        found = load.problems(result, tokens)
        if found:
            raise RuntimeError(f"{clients} clients: {'; '.join(found)}")
        return result

    try:
        level(len(senders), 1, 16)  # the warm-up
        levels = {}
        for clients in order:
            each = serving.requests_per_client(clients)
            result, gates = bracket(lambda n=clients, r=each: level(n, r, serving.MAX_TOKENS))
            levels[str(clients)] = result | gates
        return levels
    finally:
        for _, client in pairs:
            client.close()


def reported_slots(engine: str, log_text: str) -> int | None:
    """How many slots the llama-server under test says it has, from its log."""
    found = re.findall(r"n_slots = (\d+)", log_text)
    return int(found[-1]) if found and engine != "mlx" else None


def phase_serve(out: Path, rest_s: float, wait_s: float) -> dict:
    data: dict = {
        "max_tokens": serving.MAX_TOKENS,
        "context_per_slot": CONTEXT_PER_SLOT,
        "rest_before_level_s": rest_s,
        "machine_before": machine_state(),
        "configs": {k: v | {"runs": []} for k, v in serving.CONFIGS.items()},
    }
    logs = ROOT / "scratch" / "day07"
    logs.mkdir(parents=True, exist_ok=True)
    for round_number in range(ROUNDS):
        for place, name in enumerate(serving.config_order(round_number)):
            if shutil.disk_usage(ROOT).free < MIN_FREE_DISK:
                raise RuntimeError("the disk is nearly full")
            config = serving.CONFIGS[name]
            _, _, model, extra = command(config)
            log_path = logs / f"r{round_number}_{place}.log"
            order = serving.level_order(round_number)

            def bracket(step):
                time.sleep(rest_s)
                return probed(step, wait_s)

            server = start(config, log_path)
            try:
                url = f"http://127.0.0.1:{PORT}"
                levels = run_levels(url, model, extra, order, 1000, bracket)
            finally:
                stop(server)
            drifted = [n for n, v in levels.items() if v["probe"]["drift"]]
            data["configs"][name]["runs"].append(
                {
                    "round": round_number,
                    "place": place,
                    "order": order,
                    "ended": now(),
                    "slots_reported": reported_slots(
                        config["engine"], log_path.read_text(errors="replace")
                    ),
                    "levels": levels,
                }
            )
            (out / "serve.partial.json").write_text(json.dumps(data) + "\n")
            print(
                f"round {round_number} {name}: "
                + " ".join(f"{c}={v['output_tps']:.0f}" for c, v in levels.items())
                + (f" DRIFT at {drifted}" if drifted else ""),
                flush=True,
            )
    data["machine_after"] = machine_state()
    data["versions"] = {
        "ollama": subprocess.run(
            ["ollama", "--version"], capture_output=True, text=True
        ).stdout.strip(),
        "mlx": version("mlx"),
        "mlx_lm": version("mlx-lm"),
    }
    data["model_files"] = {
        "gguf": {"bytes": GGUF.stat().st_size, "sha256": env.sha256_of(GGUF)},
        "ollama_blob": {"bytes": OLLAMA_BLOB.stat().st_size, "sha256": env.sha256_of(OLLAMA_BLOB)},
        "mlx": {
            "bytes": (MLX_MODEL / "model.safetensors").stat().st_size,
            "sha256": env.sha256_of(MLX_MODEL / "model.safetensors"),
        },
    }
    return data


def phase_client() -> dict:
    """Can the load generator keep up? 16 streams at a known rate from a separate process."""
    interval, first, tokens = 0.01, 0.05, serving.MAX_TOKENS
    fake = subprocess.Popen(
        [sys.executable, "-m", "inferlab.fakeserver", "--first-delay", str(first),
         "--interval", str(interval), "--tokens", str(tokens)],
        stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        url = fake.stdout.readline().strip()
        runs = []
        for run in range(3):
            pairs = [runner.http_sender(url) for _ in range(16)]
            work = [[load.payload("x", run * 100 + i, tokens)] * 3 for i in range(16)]
            runs.append(load.run_level([s for s, _ in pairs], work))
            for _, client in pairs:
                client.close()
    finally:
        fake.terminate()
        fake.wait()
    # the fake server counts one end token on top of the text events
    ideal_wall = 3 * (first + (tokens - 1) * interval)
    return {
        "clients": 16,
        "interval_s": interval,
        "ideal_wall_s": ideal_wall,
        "events_per_s": 16 / interval,
        "wall_over_ideal": [r["wall_s"] / ideal_wall for r in runs],
        "runs": runs,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=("client", "serve"), required=True)
    parser.add_argument("--rest", type=float, default=20.0, help="seconds before each level")
    parser.add_argument("--wait", type=float, default=600.0, help="longest wait for the probe")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.phase == "client":
        write(out / "client.json", phase_client())
        return 0
    if "AC Power" not in (env.power_source() or ""):
        print("refusing: not on AC power", file=sys.stderr)
        return 3
    busy = wait_quiet(300)
    if busy:
        print(f"refusing: {'; '.join(busy)}", file=sys.stderr)
        return 3
    try:
        data = phase_serve(out, args.rest, args.wait)
    except (gate.Refused, RuntimeError, ValueError) as why:
        print(f"FAILED serve: {why}", file=sys.stderr)
        return 1
    data["environment"] = env.describe(GGUF, ROOT / "third_party" / "llama.cpp")
    write(out / "serve.json", data)
    (out / "serve.partial.json").unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
