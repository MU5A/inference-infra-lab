# Day 8 log: continuous batching and paged KV memory

Appended as the work goes. Times are local (WAT).

## 0. Start, 2026-12-26, scheduled run, nobody present

- The runs of 2026-12-24 and 2026-12-25 stopped at the 8 GB disk floor (3.0 and 2.1 GiB free).
- Pre-flight today: 11 GiB free (`df -h .`), nothing to download; `gh auth status` logged in as MU5A;
  git clean apart from the untracked `STUCK.md`. The Mac was on battery at 98%. The contract
  asks for AC power on benchmark days; this day is a simulation and times nothing, so it went on.

## 1. Design, committed before the first run

- Read `tools/server/server-context.cpp` and `common/common.h` in llama.cpp at cbb1c1c: sampled
  tokens go into the batch first, then prompts up to `n_batch` (2,048 by default).
- Wrote the allocators, the scheduler and 25 tests with answers worked out by hand. All passed.
- The simulator was not run on Day 7's levels or on a mixed trace before the commit. Known at that
  point: all of Day 7's figures, the three cost constants worked out by hand, and hand estimates of
  about 184 (static), 335 (slots) and 478 tokens/s (paged).
- 01afcf0 at 09:14:33: code, tests and ten predictions.

## 2. First run

- `python scripts/day08_run.py`, 6 s. Predictions 1, 6, 7 and 8 failed. No limit was changed.
- Prediction 7 was a surprise: blocks of 1 cell slower than blocks of 16. The table showed 178
  preemptions against 53. Suspected the admission rule, which keeps free one block per running
  sequence, so its size shrinks with the block.

## 3. Ablation, added after seeing the results

- `headroom` sets that room in cells. Blocks of 1, 16 and 64 with 0, 16 and 64 cells: at equal room
  the median throughput of blocks of 1 and 16 is the same within 1%, and no single seed differs by
  more than 2.3%. So the rule was the cause.
- Rerun compared with the first run: every figure and verdict that existed before is identical.
- The verdict table now shows the observed range for predictions that held as well.
