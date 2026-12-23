# Day 7 log: serving engines on this machine

Appended as the work goes. Times are local (WAT).

## 0. Start, 2026-12-23, scheduled run, nobody present

- The day was stuck from 2026-11-28 to 2026-12-22: first for want of downloads, which the owner
  approved and which were fetched in a live session on 2026-12-20, then on the 8 GB disk floor.
- Pre-flight, 09:06: 8.1 GiB free (`df -h .`), just above the floor; nothing to download or build;
  `gh auth status` logged in as MU5A; git clean apart from the untracked `STUCK.md`; AC power, 100%
  charged; no thermal or performance warning; load average 1.77, 1.99, 2.04; Docker not running.
- In place since 2026-12-20: the Day 1 GGUF (sha256 74a4da8c...), the MLX model
  `mlx-community/Qwen2.5-0.5B-Instruct-4bit` at revision a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3,
  `mlx-lm` 0.32.2 with `mlx` 0.32.4, Ollama 0.32.5 with `qwen2.5:0.5b`.

## 1. Design, committed before any timing

- Smoke test of the three servers with every timing hidden, to learn their fields. What it showed:
  - Ollama 0.32.5 starts its own `llama-server`, with `-np 1` unless `OLLAMA_NUM_PARALLEL` is set,
    and `-b 512 -ub 512 --context-shift`. Its config line prints `OLLAMA_NUM_PARALLEL:1`.
  - The MLX server batches only requests without a seed (`_is_batchable` in its `server.py`), so
    the Day 7 requests carry none. They are greedy.
- The machine's own Ollama service was left alone. Each Ollama run here is a separate
  `ollama serve` on port 8097 with `OLLAMA_NOPRUNE=1` and `OLLAMA_NO_CLOUD=1`.
- Ollama's model file is a different Q4_K_M file from Day 1's, so a llama.cpp configuration that
  loads Ollama's own file was added. That pair is the like-for-like engine comparison.
- Dry run of all seven configurations at 2 clients, output rates not printed: every reply was
  exactly 128 tokens, prompts 291 to 294 tokens on every engine, no cached prompt tokens except 28
  on the MLX server (the chat template's start, which every prompt shares).
- `--phase client`: 16 streams of 100 events/s each from a fake server in another process. Wall
  time was 1.014, 1.010 and 1.010 times the ideal, so the load generator is not the bottleneck at
  1,600 events/s. This was first run before one test was fixed and rerun after; the load code did
  not change between them.
- Ten predictions are in the docstring of `src/inferlab/serving.py`.

## 2. Attempt 1, rejected

- The first commit command failed on a shell error in its em dash check, so the background run
  started a few seconds before the predictions were committed: 7d8bd8b at 09:13:55, with no output
  yet; the first server started at 09:14:28, after the commit.
- 09:14 to 09:53, `--phase serve`, exit 0. The after-probe was more than 20% below the baseline for
  12 of 21 server processes (lowest 81 tokens/s; every before-probe was 160 to 164), and only 10 of
  35 throughput figures repeated within 10%. Moved to `results/rejected/` with the reason.
- Protocol change, made after seeing it: about half the requests per level, and a 20 s rest and a
  probe on both sides of every level. A figure with a drifting probe counts as unstable. No
  prediction, limit, level or configuration changed. Attempt 2 is therefore not blind.
- One more attempt only. If it is not steady either, the unsteady figures are reported as such.

## 3. Attempt 2, the cited one

- 09:54 to 10:48, `--phase serve`, exit 0, `results/serve.json`. 1,344 requests, none failed, every
  reply 128 tokens. Before-probes 159.4 to 165.1 tokens/s. 20 of 105 levels ended with a slow probe
  (lowest 64.9), all on the one-slot, four-slot and Ollama configurations. 12 levels were contended.
- 20 of 35 throughput figures are steady. Six predictions are not judged. Not rerun, as decided.
- Found while reading the tables: the "16 against 1" column and the wave table showed ratios built on
  unstable figures without saying so. Both are marked now, with a test and a mutation each.
- Documentation study: read through a web-fetch agent on 2026-12-23. Defaults it saw only in a
  summary of unread text (vLLM prefix caching, SGLang's speculative setting) were left out.
- `ruff check .`, `ruff format --check .`: clean. `pytest -q`: 642 passed.
- `python scripts/mutation_check.py`, now able to run in shards: 204 breakages in four clones at
  once, 10:51 to 11:09, all caught, none missed or skipped. The unmutated suite was first run in all
  four clones at the same time and passed, so the load of the other shards does not fail it.
