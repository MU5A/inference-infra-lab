### The cost of one engine step, set from Day 7

| Part of a step | Cost |
|---|---|
| Any step at all | 5.95 ms |
| Each sequence that gets a token | 0.782 ms |
| Each prompt token | 0.3176 ms |

### Day 7 replayed (simulated against measured)

| Day 7 configuration | Clients | Role | Simulated tokens/s | Measured | Ratio | Simulated first token (ms) | Measured | Ratio |
|---|---|---|---|---|---|---|---|---|
| llama.cpp, 1 slot | 1 | held out | 134 | 107 (unstable) | 1.26 (unstable) | 96 | 109 (unstable) | 0.88 (unstable) |
| llama.cpp, 1 slot | 2 | held out | 134 | 90 (unstable) | 1.50 (unstable) | 1048 | 1161 (unstable) | 0.90 (unstable) |
| llama.cpp, 1 slot | 4 | held out | 134 | 144 (unstable) | 0.93 (unstable) | 2952 | 2751 (unstable) | 1.07 (unstable) |
| llama.cpp, 1 slot | 8 | held out | 134 | 90 (unstable) | 1.50 (unstable) | 6760 | 9660 (unstable) | 0.70 (unstable) |
| llama.cpp, 1 slot | 16 | held out | 134 | 140 | 0.96 | 14375 | 13571 | 1.06 |
| llama.cpp, 4 slots | 1 | held out | 134 | 108 (unstable) | 1.25 (unstable) | 96 | 109 | 0.89 |
| llama.cpp, 4 slots | 2 | held out | 224 | 199 | 1.13 | 187 | 194 | 0.96 |
| llama.cpp, 4 slots | 4 | held out | 337 | 318 (unstable) | 1.06 (unstable) | 368 | 401 (unstable) | 0.92 (unstable) |
| llama.cpp, 4 slots | 8 | held out | 337 | 291 | 1.16 | 1889 | 1886 | 1.00 |
| llama.cpp, 4 slots | 16 | held out | 337 | 297 (unstable) | 1.13 (unstable) | 4932 | 5478 (unstable) | 0.90 (unstable) |
| llama.cpp, 16 slots | 1 | fitted | 134 | 137 | 0.98 | 96 | 96 | 1.00 |
| llama.cpp, 16 slots | 2 | fitted | 224 | 212 | 1.06 | 187 | 193 | 0.97 |
| llama.cpp, 16 slots | 4 | fitted | 337 | 337 | 1.00 | 368 | 387 | 0.95 |
| llama.cpp, 16 slots | 8 | held out | 448 | 499 (unstable) | 0.90 (unstable) | 648 | 742 (unstable) | 0.87 (unstable) |
| llama.cpp, 16 slots | 16 | held out | 538 | 588 | 0.92 | 652 | 791 | 0.82 |

### 400 waiting requests, 4,096 cells of cache: median (range) over five seeds

| Policy | Output tokens/s | Sequences held | Memory reserved (%) | Memory holding tokens (%) | Median token gap (ms) | p99 token gap (ms) |
|---|---|---|---|---|---|---|
| Static, fixed slots | 193 (184 to 197) | 4.0 (4.0 to 4.0) | 100 (100 to 100) | 20 (19 to 21) | 9.1 (9.1 to 9.1) | 9 (9 to 9) |
| Continuous, fixed slots | 345 (333 to 345) | 4.0 (4.0 to 4.0) | 100 (100 to 100) | 37 (35 to 39) | 9.1 (9.1 to 9.1) | 90 (88 to 96) |
| Continuous, first-fit regions | 344 (329 to 352) | 4.2 (4.0 to 4.2) | 79 (77 to 80) | 37 (37 to 40) | 9.1 (9.1 to 9.1) | 89 (85 to 94) |
| Continuous, paged (16) | 465 (450 to 477) | 10.2 (9.7 to 10.6) | 94 (94 to 94) | 92 (92 to 92) | 13.8 (13.8 to 14.6) | 186 (178 to 192) |

### Block size, same backlog

| Cells per block | Output tokens/s | Memory holding tokens (%) | Preemptions | Prompt work that was repeated (%) |
|---|---|---|---|---|
| 1 | 429 (414 to 439) | 96 (96 to 96) | 178 (135 to 192) | 32.0 (26.7 to 34.1) |
| 16 | 465 (450 to 477) | 92 (92 to 92) | 53 (43 to 62) | 12.9 (10.6 to 14.7) |
| 64 | 466 (451 to 479) | 79 (79 to 81) | 2 (1 to 8) | 0.6 (0.5 to 2.6) |
| 256 | 399 (387 to 408) | 52 (51 to 53) | 0 (0 to 0) | 0.0 (0.0 to 0.0) |

### p95 time to first token (s) when requests arrive at random

| Policy | 1.0 requests/s | 1.5 requests/s | 2.0 requests/s | 2.5 requests/s | 3.0 requests/s |
|---|---|---|---|---|---|
| Static, fixed slots | 4.6 (3.0 to 5.9) | 18.2 (8.2 to 22.5) | 61.0 (50.7 to 76.6) | 99.1 (89.2 to 117.8) | 124.2 (115.5 to 142.7) |
| Continuous, fixed slots | 0.2 (0.2 to 0.3) | 0.8 (0.3 to 1.1) | 2.1 (0.9 to 3.8) | 5.1 (2.8 to 8.1) | 15.7 (12.5 to 22.0) |
| Continuous, first-fit regions | 0.2 (0.2 to 0.2) | 0.9 (0.3 to 1.1) | 2.2 (0.8 to 4.5) | 4.7 (2.6 to 8.8) | 15.4 (13.5 to 23.0) |
| Continuous, paged (16) | 0.2 (0.2 to 0.2) | 0.2 (0.2 to 0.2) | 0.2 (0.2 to 0.2) | 0.3 (0.2 to 1.5) | 1.3 (0.4 to 4.1) |

### The ten predictions

| # | Prediction | Outcome | Range over seeds or levels |
|---|---|---|---|
| 1 | Held-out levels: simulated throughput within 15% of measured | failed | simulated / measured: 0.916 to 1.16 (predicted 0.85 to 1.15) |
| 2 | Held-out levels: simulated median time to first token within a factor of 2 | held | simulated / measured: 0.824 to 1.06 (predicted 0.5 to 2) |
| 3 | Backlog: continuous at least 1.5x static, on the same slots | held | continuous / static: 1.75 to 1.82 (predicted at least 1.5) |
| 4 | Backlog: paged at least 1.25x fixed slots | held | paged / slots: 1.35 to 1.38 (predicted at least 1.25) |
| 5 | Backlog: tokens fill at most 50% of memory with slots, at least 85% with pages | held | share with slots: 0.355 to 0.394 (predicted 0 to 0.5); share with pages: 0.918 to 0.923 (predicted 0.85 to 1) |
| 6 | Backlog: first-fit between slots and pages, with at least one refusal for want of a hole | failed | first-fit / slots: 0.986 to 1.02 (predicted at least 1); first-fit / paged: 0.726 to 0.748 (predicted 0 to 1); refused tries, one per step: 6,403 to 8,256 (predicted at least 1) |
| 7 | Blocks of 16 within 3% of blocks of 1; blocks of 256 lose at least 5% to 16 | failed | 16 / 1: 1.07 to 1.09 (predicted 0.97 to 1.03); 256 / 16: 0.852 to 0.86 (predicted 0 to 0.95) |
| 8 | Paged: reprocessed tokens at most 10% of all prompt work | failed | repeated share: 0.106 to 0.147 (predicted 0 to 0.1) |
| 9 | 2 requests a second: static's p95 first token at least 5x continuous, on the same slots | held | static / continuous: 13.5 to 64.5 (predicted at least 5) |
| 10 | Backlog: p99 token gap at least 5x longer with continuous than static, same slots | held | continuous / static: 9.66 to 10.6 (predicted at least 5) |

### Added afterwards: the same headroom at every block size

| Cells per block | Cells kept free per running sequence | Output tokens/s | Preemptions | Sequences held |
|---|---|---|---|---|
| 1 | 0 | 425 (414 to 439) | 196 (168 to 210) | 10.7 (10.2 to 11.1) |
| 1 | 16 | 464 (454 to 481) | 54 (43 to 69) | 10.4 (9.9 to 10.8) |
| 1 | 64 | 476 (459 to 489) | 3 (1 to 5) | 9.3 (9.0 to 9.7) |
| 16 | 0 | 425 (415 to 443) | 185 (176 to 207) | 10.5 (10.0 to 10.9) |
| 16 | 16 | 465 (450 to 477) | 53 (43 to 62) | 10.2 (9.7 to 10.6) |
| 16 | 64 | 474 (457 to 487) | 2 (1 to 4) | 9.2 (8.8 to 9.6) |
| 64 | 0 | 426 (414 to 439) | 164 (154 to 190) | 9.8 (9.4 to 10.2) |
| 64 | 16 | 458 (446 to 475) | 48 (43 to 68) | 9.5 (9.2 to 10.0) |
| 64 | 64 | 466 (451 to 479) | 2 (1 to 8) | 8.7 (8.4 to 9.1) |
