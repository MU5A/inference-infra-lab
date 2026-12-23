"""Judge Day 7's predictions and render its tables from the committed result files.

Reads `results/serve.json`, `results/client.json`, `engines.json` and Day 6's analysis; writes
`results/analysis.json`, `results/tables.md` and `results/engines_table.md`.

usage: python scripts/day07_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from inferlab import serving_report as report

DAYS = Path(__file__).resolve().parents[1] / "days"
DAY = DAYS / "07-serving-engines"
DAY6 = DAYS / "06-prefill-decode" / "results" / "analysis.json"


def read(path: Path):
    return json.loads(path.read_text())


def main() -> int:
    study = read(DAY / "engines.json")
    missing = report.check_facts(study)
    if missing:
        print("\n".join(missing), file=sys.stderr)
        return 1
    results = DAY / "results"
    analysis = report.analyze(
        read(results / "serve.json"), read(results / "client.json"), read(DAY6)
    )
    (results / "analysis.json").write_text(json.dumps(analysis, indent=1) + "\n")
    (results / "tables.md").write_text(report.render(analysis) + "\n")
    (results / "engines_table.md").write_text(report.study_table(study) + "\n")
    for v in analysis["verdicts"]:
        print(f"{v['number']:>2} {v['outcome']:<10} {v['prediction']}")
        for f in v["failures"]:
            print(f"      {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
