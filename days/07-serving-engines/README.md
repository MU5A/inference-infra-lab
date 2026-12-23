# Day 7: Serving engines on this machine

**Stage:** 4, Serving engines and constrained decoding. **Label:** M (llama.cpp, Ollama and the MLX
server on this machine), S (the wave model) and L (vLLM, SGLang, TGI and TensorRT-LLM, from their
documentation). **Date:** 2026-12-23, an unattended scheduled run. **Time spent:** 09:06 to about
11:00 WAT, of which the cited measurement took 09:54 to 10:48.

## Goal

Put 1 to 16 concurrent clients on three serving engines and see what parallel slots buy: how much
more output the machine produces in total, and what each client pays in waiting and in speed. Compare
four engines that need data-centre hardware from their documentation.

How the results were judged: ten predictions with fixed limits are in the docstring of
`src/inferlab/serving.py`, committed (7d8bd8b) before any Day 7 timing. The first attempt was
rejected, so they were not blind for the second, which is the one cited. Three held, one failed and
six could not be judged, because a figure they rest on did not repeat.

## Environment

- MacBook Air (Mac15,12): Apple M3, 8 CPU cores, 16 GB, macOS 26.2, Python 3.12.8.
- llama.cpp commit cbb1c1c, Metal, all layers on the GPU, prompt cache off.
- Ollama 0.32.5, a separate `ollama serve` started for each run. It starts its own copy of
  `llama-server`, with one slot unless `OLLAMA_NUM_PARALLEL` says otherwise.
- `mlx-lm` 0.32.2 with `mlx` 0.32.4, `mlx_lm.server` with its default settings.
- Context: 1,024 tokens per slot for llama.cpp and Ollama.
- Three different files of one model, Qwen2.5-0.5B-Instruct, so only configurations sharing a file
  compare engines and nothing else:

| File | Bytes | sha256 |
|---|---|---|
| Day 1's `qwen2.5-0.5b-instruct-q4_k_m.gguf` | 491,400,032 | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| Ollama's `qwen2.5:0.5b`, also Q4_K_M | 397,807,936 | `c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515` |
| `mlx-community/Qwen2.5-0.5B-Instruct-4bit`, `model.safetensors` | 278,064,920 | `ddffab9cbc7bf6dde941c6724841eeca8981fcfa81ca20ff8efff1396326d153` |

- Machine state at the start of the cited run (09:54): AC power, no thermal or performance warning
  recorded, load average 2.75, 2.85 and 3.02, 55% of memory free, 1.4 GB of swap in use. Docker was
  not running. A browser was open.

## What I did

1. Wrote a closed-loop load generator (`src/inferlab/load.py`): N clients start together and each
   sends its next request when its last one ends. Every prompt is synthetic, 283 to 287 tokens, and
   different from its first word, so a prefix cache can reuse only the chat template. Every reply is
   exactly 128 tokens, greedy. Throughput is output tokens over the time from the first request sent
   to the last reply finished.
2. Checked the generator against a fake server in another process: 16 streams at 1,600 events a
   second in total took 1.010 to 1.014 times the ideal time (`results/client.json`).
3. Committed the predictions, then ran attempt 1. The machine slowed under it, so it was rejected
   ([`results/rejected/`](results/rejected/README.md)).
4. Changed the protocol, committed that (89cf368), and ran attempt 2: three rounds, each starting all
   seven configurations once as their own server process, with the order of configurations and client
   levels changed by round. Before every level came a 20 s rest and Day 1's decode probe, and the
   probe again right after. The CPU neighbour sampler ran throughout. 1,344 requests, none failed.
5. Read the documentation of the four other engines and recorded each fact with its page in
   `engines.json`.
6. Rendered everything with `python scripts/day07_report.py`.

## Results

Generated from the result files by `scripts/day07_report.py` and embedded verbatim (a test checks
this). Each figure is the median of three server processes. "(unstable)" marks a figure whose runs
varied by more than 10% or that had a slow decode probe after it, and any ratio built on one. Those
are shown but not cited, and judge nothing.

### Output throughput, all clients together (tokens/s)

| Configuration | 1 client | 2 clients | 4 clients | 8 clients | 16 clients | 16 against 1 |
|---|---|---|---|---|---|---|
| llama.cpp, 1 slot | 107 (unstable) | 90 (unstable) | 144 (unstable) | 90 (unstable) | 140 | 1.31x (unstable) |
| llama.cpp, 4 slots | 108 (unstable) | 199 | 318 (unstable) | 291 | 297 (unstable) | 2.75x (unstable) |
| llama.cpp, 16 slots | 137 | 212 | 337 | 499 (unstable) | 588 | 4.28x |
| llama.cpp, 16 slots, Ollama's file | 140 | 212 | 349 | 509 | 600 | 4.29x |
| Ollama, as installed | 114 (unstable) | 93 (unstable) | 125 (unstable) | 87 (unstable) | 124 | 1.08x (unstable) |
| Ollama, 16 slots | 113 (unstable) | 137 (unstable) | 155 (unstable) | 185 | 349 | 3.10x (unstable) |
| MLX server | 152 | 263 | 371 | 421 | 523 | 3.45x |

### Range of that throughput over the three server processes (tokens/s)

| Configuration | 1 client | 2 clients | 4 clients | 8 clients | 16 clients |
|---|---|---|---|---|---|
| llama.cpp, 1 slot | 87 to 144 | 73 to 142 | 76 to 144 | 76 to 143 | 138 to 140 |
| llama.cpp, 4 slots | 97 to 132 | 184 to 204 | 215 to 331 | 284 to 342 | 262 to 342 |
| llama.cpp, 16 slots | 133 to 142 | 198 to 213 | 333 to 338 | 300 to 499 | 587 to 592 |
| llama.cpp, 16 slots, Ollama's file | 122 to 141 | 196 to 214 | 347 to 350 | 504 to 511 | 594 to 601 |
| Ollama, as installed | 69 to 116 | 88 to 123 | 80 to 125 | 85 to 125 | 124 to 124 |
| Ollama, 16 slots | 50 to 115 | 93 to 173 | 144 to 202 | 184 to 208 | 348 to 352 |
| MLX server | 124 to 152 | 259 to 265 | 367 to 372 | 418 to 426 | 515 to 525 |

### Median time to first token (ms)

| Configuration | 1 client | 2 clients | 4 clients | 8 clients | 16 clients |
|---|---|---|---|---|---|
| llama.cpp, 1 slot | 109 (unstable) | 1161 (unstable) | 2751 (unstable) | 9660 (unstable) | 13571 |
| llama.cpp, 4 slots | 109 | 194 | 401 (unstable) | 1886 | 5478 (unstable) |
| llama.cpp, 16 slots | 96 | 193 | 387 | 742 (unstable) | 791 |
| llama.cpp, 16 slots, Ollama's file | 96 | 194 | 370 (unstable) | 741 | 1048 |
| Ollama, as installed | 198 (unstable) | 1204 (unstable) | 3132 (unstable) | 10118 (unstable) | 15349 |
| Ollama, 16 slots | 206 (unstable) | 295 (unstable) | 551 (unstable) | 828 | 1313 |
| MLX server | 105 | 183 | 332 | 692 | 1233 |

### Median decode rate of one stream (tokens/s)

| Configuration | 1 client | 2 clients | 4 clients | 8 clients | 16 clients |
|---|---|---|---|---|---|
| llama.cpp, 1 slot | 133.3 (unstable) | 122.7 (unstable) | 159.8 (unstable) | 99.8 (unstable) | 155.3 |
| llama.cpp, 4 slots | 138.3 | 116.9 | 105.9 (unstable) | 104.8 | 94.5 (unstable) |
| llama.cpp, 16 slots | 156.0 | 124.9 | 112.1 | 97.5 (unstable) | 47.7 |
| llama.cpp, 16 slots, Ollama's file | 155.2 | 125.6 | 115.8 | 100.6 | 53.0 |
| Ollama, as installed | 138.1 (unstable) | 135.2 (unstable) | 138.3 (unstable) | 104.6 (unstable) | 137.6 |
| Ollama, 16 slots | 138.3 (unstable) | 85.8 (unstable) | 47.5 (unstable) | 26.6 | 27.7 |
| MLX server | 159.1 | 150.9 | 114.3 | 66.5 | 44.4 |

### The wave model against the measurement

| Configuration | Clients | Modelled (tokens/s) | Measured (tokens/s) | Measured / modelled |
|---|---|---|---|---|
| llama.cpp, 4 slots | 1 | 144 | 108 | 0.75 (unstable) |
| llama.cpp, 4 slots | 2 | 251 | 199 | 0.79 |
| llama.cpp, 4 slots | 4 | 399 | 318 | 0.80 (unstable) |
| llama.cpp, 16 slots | 1 | 144 | 137 | 0.96 |
| llama.cpp, 16 slots | 2 | 251 | 212 | 0.85 |
| llama.cpp, 16 slots | 4 | 399 | 337 | 0.84 |
| llama.cpp, 16 slots | 8 | 567 | 499 | 0.88 (unstable) |
| llama.cpp, 16 slots | 16 | 720 | 588 | 0.82 |

### The ten predictions

| # | Prediction | Outcome | Detail |
|---|---|---|---|
| 1 | One slot: 16 clients get within 10% of the throughput of 1 | not judged | not judged: llama.cpp, 1 slot, 1 clients, output_tps did not repeat within 10% |
| 2 | One slot: time to first token at 16 clients is at least 50x that at 1 | not judged | not judged: llama.cpp, 1 slot, 1 clients, ttft_s did not repeat within 10% |
| 3 | 16 slots: 16 clients get at least 3x the throughput of 1 | held | held |
| 4 | The wave model is within 30% at every level with no more clients than slots | not judged | not judged: llama.cpp, 4 slots, 1 clients, output_tps did not repeat within 10%; not judged: llama.cpp, 4 slots, 4 clients, output_tps did not repeat within 10%; not judged: llama.cpp, 16 slots, 8 clients, output_tps did not repeat within 10% |
| 5 | 16 slots: a stream at 16 clients decodes at 0.3 to 0.7 of a lone stream's speed | held | held |
| 6 | 1 client gets within 10% on 16 slots of what it gets on 1 slot | not judged | not judged: llama.cpp, 1 slot, 1 clients, output_tps did not repeat within 10% |
| 7 | Same file, 16 slots, 16 clients: Ollama within 20% of llama.cpp | failed | Ollama / llama.cpp was 0.58, predicted 0.8 to 1.2 |
| 8 | Ollama as installed: 16 clients get less than 1.3x the throughput of 1 | not judged | not judged: Ollama, as installed, 1 clients, output_tps did not repeat within 10% |
| 9 | 1 client: the MLX server is faster than llama.cpp with the Day 1 file | not judged | not judged: llama.cpp, 1 slot, 1 clients, output_tps did not repeat within 10% |
| 10 | MLX server: 16 clients get at least 3x the throughput of 1 | held | held |

What the steady figures show:

- **Slots turn waiting into throughput.** At 16 clients, llama.cpp with the Day 1 file gives 140
  tokens/s on one slot and 588 on 16, and the median wait for a first token drops from 13,571 to 791
  ms. On 16 slots, going from 1 client to 16 raises the total from 137 to 588 tokens/s (4.28x,
  prediction 3).
- **Each client pays for it in speed.** On those 16 slots a lone stream decodes at 156.0 tokens/s and
  one of 16 at 47.7, or 0.306 of that. Prediction 5 allowed 0.3 to 0.7, so it held only just.
- **Ollama as installed serves one request at a time.** At 16 clients it gives 124 tokens/s with a
  median first token after 15,349 ms. With `OLLAMA_NUM_PARALLEL=16` it gives 349 tokens/s and 1,313
  ms.
- **On the same file, Ollama with 16 slots reached 0.58 of llama.cpp's throughput** at 16 clients:
  349 against 600 tokens/s. I predicted within 20% (prediction 7, failed).
- **The MLX server batches without being asked.** It went from 152 tokens/s at 1 client to 523 at 16
  (3.45x, prediction 10). Next to llama.cpp with 16 slots and Ollama's file it was ahead at 1 client
  (152 against 140) and behind at 8 (421 against 509) and 16 (523 against 600). It reads a smaller
  file in a different quantization, so this compares packages, not engines.
- **The wave model is too optimistic.** On the five steady levels the measurement is 0.79 to 0.96 of
  the model, always below it. Prediction 4 is not judged, because three of its eight levels were not
  steady.

### Engines that need other hardware (studied, nothing run)

From each project's own pages, read 2026-12-23 through a web-fetch agent. "Not found" means only that
the pages read did not say.

| Topic | vLLM | SGLang | TGI | TensorRT-LLM |
|---|---|---|---|---|
| Batching | Continuous batching ([source](https://docs.vllm.ai/en/latest/)) | Not found on the pages read | Continuous batching ([source](https://huggingface.co/docs/text-generation-inference/index)) | In-flight batching, given as another name for continuous batching ([source](https://nvidia.github.io/TensorRT-LLM/features/paged-attention-ifb-scheduler.html)) |
| KV cache memory | PagedAttention; blocks come from a pool allocated up front, with reference counts ([source](https://docs.vllm.ai/en/latest/design/prefix_caching/)) | Paged, `--page-size` in tokens; pool sized by `--mem-fraction-static` ([source](https://docs.sglang.io/docs/advanced_features/server_arguments.md)) | Paged attention, crediting vLLM ([source](https://huggingface.co/docs/text-generation-inference/index)) | Contiguous or paged; paged splits the cache into managed blocks ([source](https://nvidia.github.io/TensorRT-LLM/features/paged-attention-ifb-scheduler.html)) |
| Prefix reuse | Hashes full blocks, evicts least recently used; default not confirmed ([source](https://docs.vllm.ai/en/latest/design/prefix_caching/)) | RadixAttention, turned off with `--disable-radix-cache` ([source](https://docs.sglang.io/docs/advanced_features/server_arguments.md)) | Has a prefix caching structure; default not stated ([source](https://huggingface.co/docs/text-generation-inference/conceptual/chunking)) | Block reuse from a radix tree, on by default (`enable_block_reuse`) ([source](https://nvidia.github.io/TensorRT-LLM/features/kvcache.html)) |
| Chunked prefill | On by default whenever possible; tuned with `max_num_batched_tokens` ([source](https://docs.vllm.ai/en/latest/configuration/optimization/)) | `--chunked-prefill-size`; -1 turns it off ([source](https://docs.sglang.io/docs/advanced_features/server_arguments.md)) | Mentioned as chunking code, with no option named ([source](https://huggingface.co/docs/text-generation-inference/conceptual/chunking)) | Chunked context; the page advises always enabling it ([source](https://nvidia.github.io/TensorRT-LLM/features/paged-attention-ifb-scheduler.html)) |
| Constrained output | xgrammar and guidance backends, chosen automatically by default ([source](https://docs.vllm.ai/en/latest/features/structured_outputs/)) | XGrammar (default), Outlines, Llguidance ([source](https://docs.sglang.io/docs/advanced_features/structured_outputs.md)) | Grammar or JSON schema compiled to a state machine that masks tokens ([source](https://huggingface.co/docs/text-generation-inference/conceptual/guidance)) | XGrammar and LLGuidance ([source](https://nvidia.github.io/TensorRT-LLM/features/guided-decoding.html)) |
| Speculative decoding | Draft model, n-gram, suffix, EAGLE, MTP and others ([source](https://docs.vllm.ai/en/latest/features/speculative_decoding/)) | EAGLE, EAGLE3, standalone draft, n-gram and others ([source](https://docs.sglang.io/docs/advanced_features/speculative_decoding.md)) | Medusa and n-gram ([source](https://huggingface.co/docs/text-generation-inference/conceptual/speculation)) | Draft and target, EAGLE 3, MTP, PARD and others; n-gram deprecated ([source](https://nvidia.github.io/TensorRT-LLM/features/speculative-decoding.html)) |
| Prefill and decode on separate workers | Yes, labelled experimental ([source](https://docs.vllm.ai/en/latest/features/disagg_prefill/)) | Yes, `--disaggregation-mode`, Mooncake transfer by default ([source](https://docs.sglang.io/docs/advanced_features/pd_disaggregation.md)) | Not found on the pages read | Yes, with NIXL transfer ([source](https://nvidia.github.io/TensorRT-LLM/features/disagg-serving.html)) |
| Hardware listed | NVIDIA, AMD and Intel GPUs, CPUs; plugins include TPU and Apple silicon ([source](https://github.com/vllm-project/vllm)) | NVIDIA, AMD, TPU, Intel, Ascend, and Apple silicon through Metal and MLX ([source](https://github.com/sgl-project/sglang)) | NVIDIA, AMD, Inferentia, Intel GPU, Gaudi, TPU ([source](https://github.com/huggingface/text-generation-inference)) | NVIDIA only: Ampere, Ada, Hopper, Blackwell ([source](https://nvidia.github.io/TensorRT-LLM/supported-hardware.html)) |
| Project status | Active ([source](https://github.com/vllm-project/vllm)) | Active ([source](https://github.com/sgl-project/sglang)) | Repository archived 2026-03-21; its docs point to vLLM and SGLang ([source](https://github.com/huggingface/text-generation-inference)) | Active ([source](https://github.com/NVIDIA/TensorRT-LLM)) |
| Licence | Apache-2.0 ([source](https://github.com/vllm-project/vllm)) | Apache-2.0 ([source](https://github.com/sgl-project/sglang)) | Apache-2.0 ([source](https://github.com/huggingface/text-generation-inference)) | Apache-2.0 unless stated, with some NVIDIA-licensed kernels ([source](https://github.com/NVIDIA/TensorRT-LLM/blob/main/LICENSE)) |

What I take from it: all four name some form of paged cache memory and constrained output. Three name
continuous batching, the feature measured above; the SGLang pages read did not use the term. TGI is no longer an option for new work: its
repository is archived and its own documentation points to vLLM and SGLang.

## What failed or surprised me

- **Attempt 1 was thrown away.** With five levels back to back, the decode probe after the run was
  more than 20% low for 12 of 21 server processes. Resting and probing around every level, with about
  half the requests, was decided after seeing that.
- **Attempt 2 was better but not clean.** 20 of its 105 levels ended with a slow probe, and 20 of the
  35 throughput figures are steady. The slow levels fell on the one-slot, four-slot and Ollama rows;
  neither llama.cpp row with 16 slots nor the MLX row had one, although llama.cpp with 16 slots still
  gave 300 tokens/s in one round at 8 clients against 499 in the other two. I had limited myself to one more
  attempt before starting it, so nothing was rerun.
- **Six predictions could not be judged,** four of them (1, 2, 6 and 9) because the one-slot server's
  figures with a single client did not repeat. That is the simplest measurement of the day.
- **Prediction 7 failed by a wide margin**: 0.58 against a floor of 0.8.
- **Other programs were busy.** The sampler flagged 12 of the 105 levels as contended. The busiest
  were iCloud's `bird`, Apple's `ANECompilerService`, an editor and a browser tab.

## Not claimed

- **Why Ollama is slower on the same file.** It ran a different build of `llama-server` with a batch
  size of 512 against 2,048, context shifting and its own proxy in front. None was isolated.
- **Why the machine slowed.** Heat would fit Day 1, but no temperature was recorded, and other
  processes were active.
- **That one slot gives the same total at any number of clients,** or that MLX beats llama.cpp's Day 1
  file for one client. Those are predictions 1 and 9, not judged.
- **Anything about how vLLM, SGLang, TGI or TensorRT-LLM perform.** None was run.

## Limits

- One machine, one small model, one prompt length, one reply length, all clients starting together,
  1,024 tokens of context per slot. Real traffic arrives unevenly and varies in length.
- The levels are short (4 to 32 requests), so ramping up and down is part of every figure.
- The MLX server reused 27 prompt tokens, the start of the chat template, and held back up to 12
  tokens of text per reply, so its per-stream rate, which counts text events, is slightly low.
  Throughput uses the server's token counts and is not affected.
- The documentation study rests on an agent's reading. Defaults it could not see in the page text
  were left out.

## Evidence ledger entries

The rows added to [EVIDENCE.md](../../EVIDENCE.md) today:

- Parallel slots on llama.cpp: throughput, first-token wait and per-stream speed (M).
- Ollama as installed and with 16 slots, and against llama.cpp on the same file (M).
- The MLX server under 1 to 16 clients (M).
- The wave model against the steady levels (S, M).
- The four other engines from their documentation (L).
- The ten predictions: three held, one failed, six not judged.
- Built things: the load generator, the runner, the report, their tests and the deliberate breakages.
