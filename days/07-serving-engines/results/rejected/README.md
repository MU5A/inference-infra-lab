# Rejected: serving attempt 1

`serve_attempt1_drift.json`, run 2026-12-23 09:14 to 09:53. Its numbers are cited nowhere.

Each server process ran all five client levels back to back, with 20 s of rest before the process
and one decode probe on each side of it. Every probe before a process passed (160 to 164 tokens/s).
The probe after it was more than 20% below the Day 1 baseline for 12 of the 21 processes, the
lowest at 81 tokens/s, so by the rule in DAILY.md those phases do not count. Most figures also
varied by more than 10% between rounds: only 10 of the 35 throughput figures repeated.

What changed for attempt 2, decided after seeing this: fewer requests per level (4, 4, 8, 16 and 32
instead of 8, 8, 12, 24 and 48), a rest and a probe on both sides of every level instead of every
process, and a figure with any drifting probe counts as unstable. The predictions, their limits, the
client levels and the configurations stayed as they were.

The machine slowing under sustained load would fit what Day 1 saw, and other processes were also
busy at times (iCloud's `bird`, `deleted`, a Chrome tab), but neither cause was measured.
