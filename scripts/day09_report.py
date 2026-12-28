"""Run Day 9's toy study, judge the predictions and render the tables.

Reads `results/validity.json`, `results/speed.json`, `results/forced.json` and
`results/fence.json`; writes
`results/toy.json` (seeded, the same every time), `results/analysis.json` and `results/tables.md`.

usage: python scripts/day09_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from inferlab import constrain_study as study

RESULTS = Path(__file__).resolve().parents[1] / "days" / "09-constrained-decoding" / "results"


def main() -> int:
    toy = study.toy_study()
    (RESULTS / "toy.json").write_text(study.dump(toy))
    names = ("validity", "speed", "forced", "fence")
    inputs = [json.loads((RESULTS / f"{n}.json").read_text()) for n in names]
    analysis = study.analyze(*inputs, toy)
    (RESULTS / "analysis.json").write_text(study.dump(analysis))
    (RESULTS / "tables.md").write_text(study.render(analysis, toy) + "\n")
    for v in analysis["verdicts"]:
        print(f"{v['number']:>2} {v['outcome']:<10} {v['prediction']}")
        for c in v["checks"]:
            print(f"      {c['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
