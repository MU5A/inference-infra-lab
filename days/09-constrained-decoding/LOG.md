# Day 9 log: constrained decoding

Appended as the work goes. Times are local (WAT).

## 0. Start, 2026-12-28 09:06, scheduled run, nobody present

- Pre-flight: 54 GiB free (`df -h .`), nothing to download; AC power; `gh auth status` logged in as
  MU5A; git clean, no `STUCK.md`; Docker not running; no thermal or performance warning; load average
  1.98, 1.63, 1.49; 74% of memory free; no swap in use.
- llama.cpp at commit cbb1c1c (the build of Day 1).
- Read `common/sampling.cpp`, `common_sampler_sample`: the server samples a token first and asks the
  grammar about that one token. Only when the grammar rejects it does it mask the whole vocabulary
  and sample again. So a grammar has two costs, a check on every token and a full mask on some.

## 1. Code and predictions, committed before the first measurement

- `src/inferlab/constrain.py` (toy grammar, masks, decoder), `src/inferlab/extraction.py` (60 synthetic
  reports with known facts), `src/inferlab/constrain_study.py` (twelve predictions, analysis, tables).
- `python scripts/day09_run.py --smoke`, on a report the study does not use, printing no reply,
  validity or timing. First attempt: the log probabilities did not add up. With a response format the
  server's stream holds some tokens back and sends no entry for them (47 tokens, 43 entries); the
  plain response has all 47. So forced tokens are counted from plain responses, and decode speed is
  read from the server's own timer instead of the arrival of text. Both decided before any timing.
- What I had seen by then: the token counts of six replies to that one report (40 to 49 tokens), and
  from the unit tests that a random model's replies are sometimes cut off at 80 tokens.

## 2. Measurements, 2026-12-28 09:13 to 09:39

- `python scripts/day09_run.py --out days/09-constrained-decoding/results --phase speed`: 18 steps,
  none drifted, none contended. First attempt.
- `... --phase validity --rest 5`: the rest was shortened from 20 s because no timing from this phase
  is used. 6 of 18 steps drifted. Replies identical in all three processes.
- `... --phase forced`: one process, untimed.
- `python scripts/day09_report.py`: all twelve predictions held. It took over two minutes; the time
  went into recomputing the shortest ending of states already seen. With those remembered it took 17 s
  and wrote the same `toy.json`, byte for byte.

## 3. A contradiction, followed up

- Asked, no constraint: every reply was fenced. Asked, schema: no reply was, yet 0 forced tokens and
  the same 2,789 tokens. If the grammar had refused the fence, at least one token per reply would have
  been forced.
- `common/chat-auto-parser-generator.cpp` line 122 allows the JSON inside a json fence, and the
  server strips it.
- `... --phase fence`, 09:43 to 09:46, three processes, untimed: response format 60 fences generated,
  0 returned, 0 forced. The same schema as a plain grammar: 0 generated, 60 forced (one per reply).
- Counted right answers by fact: `resolved` is a constant in every cell. Prediction 7 rests on that.

## 4. Checks

- `ruff check .` and `ruff format --check .`: clean. All 773 tests pass.
- `python scripts/mutation_check.py` in six clones, 09:48:39 to 09:52:46: 276 breakages, all caught,
  none missed or skipped, on the first full run.
