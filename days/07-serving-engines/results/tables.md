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
