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

## 4. The run ended early, 2026-12-26

- Commit 7917612, then the 233 breakages in six clones. The run ended before they did, with one edit
  to the README not committed and nothing pushed.
- Outcome read the next day: 193 caught, 1 missed, 39 (shard 4) without a result. That shard hung on
  "first-fit: hole at the end forgotten": with no hole at the end nothing can be placed, and the
  simulator waited for ever in an empty engine. The process had used about 23 hours of CPU.

## 5. Finished 2026-12-27, Musa present from the second step

- The scheduled run stopped at pre-flight because of the uncommitted edit. Musa said to commit it:
  6f0021f. Then pre-flight held: 8.9 GiB free at 09:02 (35 GiB at 11:54), AC power, `gh` logged in.
- The missed breakage was "running streams do not use the token budget". The test used 20 prompt
  tokens and a budget of 11, which takes two steps whether or not the stream's token is counted. With
  21 tokens it takes three steps or two, and the breakage is caught.
- `simulate` now raises an error when an empty engine refuses a request, instead of looping. One test
  and one more breakage cover it, which makes 30 for Day 8.
- `scripts/mutation_check.py` gives up on a breakage after 900 s and counts it as noticed, and runs
  the test files that mention the broken module first. All 685 tests are still collected.
- `python scripts/day08_run.py` again with the new code: all three results files unchanged in git.
- 9eba73e. `python scripts/mutation_check.py` in five clones, 11:54:59 to 11:58:07: 234 breakages, all
  caught, none missed, skipped or timed out. The unmutated suite passed first (685 tests).
- `ruff check .`, `ruff format --check .`: clean. `pytest -q`: 685 passed.
