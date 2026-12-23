# Which Day 7 results may be cited

A figure is cited only if its three server processes agree with a coefficient of variation of at
most 10% and none of the three levels behind it ended with a decode probe more than 20% below the
Day 1 baseline. 20 of the 35 throughput figures pass. The tables mark the rest "(unstable)".

| File | What it is | Status |
|---|---|---|
| `client.json` | the load generator against a fake server of known timing, from `scripts/day07_run.py --phase client` | **cite** |
| `serve.json` | attempt 2: 21 server processes, 105 levels, with probes, CPU neighbours, machine state, versions and file digests, from `--phase serve` | **cite** the steady figures only |
| `analysis.json` | every number in the tables and the verdict on each prediction, recomputed from the files above and Day 6's analysis by a test | **cite** the steady figures only |
| `tables.md` | rendered from `analysis.json`; the write-up embeds it verbatim | **cite** |
| `engines_table.md` | rendered from `../engines.json`, the documentation study | **cite**, as study (L) |
| `rejected/` | attempt 1, during which the machine slowed | never |
