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
