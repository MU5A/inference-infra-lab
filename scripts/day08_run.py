"""Day 8: calibrate the batching simulator from Day 7 and run every experiment (label S).

Reads Day 7's `analysis.json` and `serve.json`; writes `results/simulation.json`,
`results/verdicts.json` and `results/tables.md`. Seeded, so a second run writes the same files.

usage: python scripts/day08_run.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from inferlab import batching_study as study
from inferlab import serving as sv

DAYS = Path(__file__).resolve().parents[1] / "days"
DAY7 = DAYS / "07-serving-engines" / "results"
OUT = DAYS / "08-continuous-batching" / "results"


def day7_inputs() -> tuple[dict, int]:
    serve = json.loads((DAY7 / "serve.json").read_text())
    level = serve["configs"][sv.L16]["runs"][0]["levels"]["1"]
    return json.loads((DAY7 / "analysis.json").read_text()), round(level["prompt_tokens"]["median"])


def main() -> int:
    data = study.run(*day7_inputs())
    verdicts = study.judge(data)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "simulation.json").write_text(json.dumps(data, indent=1) + "\n")
    (OUT / "verdicts.json").write_text(json.dumps(verdicts, indent=1) + "\n")
    (OUT / "tables.md").write_text(study.render(data, verdicts) + "\n")
    for v in verdicts:
        print(f"{v['number']:>2} {v['outcome']:<7} {v['prediction']}")
        for c in v["checks"]:
            print(f"      {c['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
