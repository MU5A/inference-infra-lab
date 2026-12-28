"""Day 9: what constrained decoding buys and costs, on a real server (M) and in a toy (S).

The predictions were committed before any Day 9 reply or timing had been looked at. Known then:
Day 1's speed of about 150 tokens/s for this model, how llama.cpp's sampler works (it checks the
sampled token and masks the vocabulary only when that token is refused), and, for the toy, its unit
tests, which show that some replies are cut off at 80 tokens and that the cached mask does less
work than the others.

A "forced" token is one that differs from the model's own first choice. Decoding is greedy, so the
grammar must have refused that choice.

Validity: 60 synthetic reports, two ways of asking, three constraints, three server processes. Each
prediction must hold in every process.

1.  Asked for JSON, no constraint: at most half of the replies fit the schema as they are.
2.  Asked, no constraint: at least 80% parse once a code fence is removed.
3.  Schema constraint: every reply fits the schema, asked or not.
4.  "Any JSON" constraint, not asked: at least 95% parse and at most 10% fit the schema.
5.  Not asked, no constraint: no reply parses.
6.  Asked: the share of fully correct replies under the schema is within 10 points of the share
    without a constraint, code fences removed.
7.  Under the schema, asking raises the share of fully correct replies by at least 10 points.

Speed: one stream, greedy, up to 256 tokens, three server processes, each figure steady within 10%,
by the server's own decode timer.

8.  A grammar that allows any text gives the same text and costs at most 5% more time per token.
9.  A grammar that dictates random letters costs 1 to 10 ms more for each forced token.
10. Under a schema, a list of records decodes at no less than 0.9 of its unconstrained speed.

Toy decoder, 200 seeds, a model of random logits:

11. The cached mask needs at most a fifth of the character steps of a full scan.
12. With 64 tokens to spend, the plain mask completes fewer than half of the replies and the
    budget-aware mask completes all of them.

Added after seeing the results, with no prediction: the count of right answers by fact, and the
`fence` phase. The replies under a schema had no code fence although no token had been forced. The
server's own source gives the reason: for a response format, its grammar also accepts the JSON
inside a ```json fence, and the server takes the fence off the reply. The phase compares that with
the same schema as a plain grammar that has no room for a fence.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence

from . import constrain as cd
from . import extraction as ex
from .decode_report import md
from .serving import across_runs

TASKS = 60
ROUNDS = 3
REPLY_LIMIT = 160
SPEED_TOKENS = 256
SPEED_REQUESTS = 3
LEAST_TOKENS = 100  # a shorter reply says little about speed

CONSTRAINTS = ("none", "any JSON", "schema")
CELLS = [(style, c) for style in ex.STYLES for c in CONSTRAINTS]

FREE, ANYTHING, CAPITALS, DICTATED = "text", "text, any", "text, capitals", "text, dictated"
RECORDS, RECORDS_SCHEMA = "records", "records, schema"
SPEED = (FREE, ANYTHING, CAPITALS, DICTATED, RECORDS, RECORDS_SCHEMA)
BASE = {ANYTHING: FREE, CAPITALS: FREE, DICTATED: FREE, RECORDS_SCHEMA: RECORDS}
LABELS = {
    FREE: "essay, no grammar",
    ANYTHING: "essay, grammar allows any text",
    CAPITALS: "essay, grammar allows only capitals",
    DICTATED: "essay, grammar dictates random letters",
    RECORDS: "list of records, no grammar",
    RECORDS_SCHEMA: "list of records, schema",
}
RECORDS_PROMPT = (
    "Invent 60 different support tickets. Write them as one JSON array of objects, each with the "
    'keys "ticket" (integer), "service", "severity", "minutes_down" (integer) and "resolved" '
    "(true or false). Reply with the JSON array only. This is list number {number}."
)


def dictated_text(length: int = 3000) -> str:
    rng = random.Random(9)
    return "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(length))


def speed_constraint(name: str) -> dict:
    """The request fields that switch on the grammar of a speed condition."""
    if name in (FREE, RECORDS):
        return {}
    if name == ANYTHING:
        return {"grammar": r"root ::= [^\x00]*"}
    if name == CAPITALS:
        return {"grammar": r"root ::= [A-Z0-9 .,\n]*"}
    if name == DICTATED:
        return {"grammar": f'root ::= "{dictated_text()}"'}
    listed = {"type": "array", "items": ex.SCHEMA, "minItems": 60, "maxItems": 60}
    return schema_field(listed)


def schema_field(schema: Mapping) -> dict:
    return {
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "reply", "strict": True, "schema": schema},
        }
    }


def validity_constraint(name: str) -> dict:
    if name == "none":
        return {}
    if name == "any JSON":
        return {"response_format": {"type": "json_object"}}
    return schema_field(ex.SCHEMA)


def bare_grammar() -> str:
    """The extraction schema as a grammar of the bare object, with no room for a code fence."""

    def options(values: Sequence[str]) -> str:
        return " | ".join(f'"\\"{v}\\""' for v in values)

    rule = {"ticket": "int", "service": "service", "severity": "severity"}
    rule |= {"minutes_down": "int", "resolved": "bool"}
    members = ' "," ws '.join(f'"\\"{f}\\":" ws {rule[f]} ws' for f in ex.FIELDS)
    return "\n".join(
        [
            f'root ::= "{{" ws {members} "}}"',
            r"ws ::= [ \n]{0,20}",
            'int ::= "0" | [1-9] [0-9]{0,9}',
            'bool ::= "true" | "false"',
            f"service ::= {options(ex.SERVICES)}",
            f"severity ::= {options(ex.SEVERITIES)}",
        ]
    )


FENCE = {"response format": schema_field(ex.SCHEMA), "bare grammar": {"grammar": bare_grammar()}}


def rotated(names: Sequence, round_number: int) -> list:
    """Each round starts elsewhere, so that no condition always runs first or last."""
    shift = (2 * round_number) % len(names)
    return [*names[shift:], *names[:shift]]


def forced_tokens(replies: Sequence[Mapping]) -> tuple[int, int]:
    """(tokens that were not the model's first choice, tokens) from replies with log
    probabilities. The end token counts as a token."""
    forced = total = 0
    for reply in replies:
        for choice in reply["choices"]:
            for entry in (choice.get("logprobs") or {}).get("content") or []:
                total += 1
                forced += entry["top_logprobs"][0]["id"] != entry["id"]
    return forced, total


# --------------------------------------------------------------------------- the toy

TOY_SCHEMA = {
    "type": "array",
    "minItems": 1,
    "maxItems": 3,
    "items": {
        "type": "object",
        "properties": {
            "ticket": {"type": "integer"},
            "service": {"enum": ["low", "high"]},
            "note": {"type": "string"},
            "open": {"type": "boolean"},
        },
        "required": ["ticket", "service", "note", "open"],
        "additionalProperties": False,
    },
}
SEEDS = 200
WORK_SEEDS = 40
AGREEMENTS = (0.0, 0.5, 0.9, 0.99)


def toy_budgets(grammar: cd.Grammar) -> list[int]:
    return [int(grammar.characters_to_finish(grammar.start())) + 1, 64, 96, 128, 256]


def toy_completion(seeds: int = SEEDS, budgets: Sequence[int] | None = None) -> dict:
    """How many replies are complete, by token budget. A complete reply always matches."""
    vocabulary = cd.Vocabulary(cd.toy_vocabulary())
    grammar = cd.schema_grammar(TOY_SCHEMA)
    masker = cd.Masker(grammar, vocabulary)
    model = cd.random_model(len(vocabulary))
    out = {}
    for budget in budgets or toy_budgets(grammar):
        row = {"no mask": 0, "plain mask": 0, "budget-aware mask": 0}
        for seed in range(seeds):
            text = cd.unconstrained(model, vocabulary, budget, random.Random(seed))
            row["no mask"] += grammar.matches(text)
            for name, aware in (("plain mask", False), ("budget-aware mask", True)):
                decoder = cd.Decoder(masker, budget_aware=aware)
                reply = decoder.run(model, budget, random.Random(seed))
                row[name] += reply["ended"] and grammar.matches(reply["text"])
        out[str(budget)] = row
    return {"seeds": seeds, "vocabulary": len(vocabulary), "complete": out}


def toy_work(seeds: int = WORK_SEEDS, budget: int = 128) -> dict:
    """Character steps per generated token. The lazy sampler's proposal is a permitted token with
    the given probability, and otherwise any refused one; it scans the vocabulary on refusal."""
    vocabulary = cd.Vocabulary(cd.toy_vocabulary())
    grammar = cd.schema_grammar(TOY_SCHEMA)
    names = ("scan", "trie", "cached trie")
    maskers = {n: cd.Masker(grammar, vocabulary) for n in names}
    checker = cd.Masker(grammar, vocabulary)
    lazy = dict.fromkeys(AGREEMENTS, 0)
    tokens = 0
    for seed in range(seeds):
        rng = random.Random(seed)
        state = grammar.start()
        for _ in range(budget):
            before = maskers["scan"].steps
            allowed = maskers["scan"].scan(state)
            scan_cost = maskers["scan"].steps - before
            maskers["trie"].walk(state)
            maskers["cached trie"].cached(state)
            tokens += 1
            token = rng.choice(list(allowed))
            refused = [t for t in range(len(vocabulary)) if t not in allowed]
            luck, wrong = rng.random(), rng.choice(refused)
            for agreement in AGREEMENTS:
                checker.steps = 0
                checker.check(state, token if luck < agreement else wrong)
                lazy[agreement] += checker.steps + (0 if luck < agreement else scan_cost)
            if token == vocabulary.end:
                break
            state = allowed[token]
    return {
        "tokens": tokens,
        "distinct_states": len(maskers["cached trie"]._cache),
        "steps_per_token": {n: m.steps / tokens for n, m in maskers.items()},
        "lazy_steps_per_token": {str(a): s / tokens for a, s in lazy.items()},
    }


def toy_distribution() -> dict:
    """Two possible replies, `ax` and `b`, and a model that likes `a` but hardly ever `x`."""
    return cd.masked_against_conditional([["a", "x"], ["b"]], {"a": 0.5, "b": 0.4, "x": 0.1})


def toy_study() -> dict:
    return {
        "completion": toy_completion(),
        "work": toy_work(),
        "distribution": toy_distribution(),
    }


# ----------------------------------------------------------------------- the analysis

COUNTS = ("parses", "fits", "parses_unfenced", "fits_unfenced", "correct")


def validity_figures(validity: Mapping) -> dict:
    """Per cell: each count in each process, judged again from the stored replies."""
    out = {}
    for style, constraint in CELLS:
        runs = []
        for data in validity["rounds"]:
            cell = data["cells"][f"{style} | {constraint}"]
            verdicts = [ex.judge(r["text"], ex.task(r["task"])[1]) for r in cell["replies"]]
            run = {c: sum(v[c] for v in verdicts) for c in COUNTS}
            run["right_fields"] = sum(v["right_fields"] for v in verdicts)
            run["replies"] = len(verdicts)
            run["cut_off"] = sum(r["finish_reason"] == "length" for r in cell["replies"])
            run["tokens"] = sum(r["tokens"] for r in cell["replies"])
            runs.append(run)
        texts = [
            [r["text"] for r in data["cells"][f"{style} | {constraint}"]["replies"]]
            for data in validity["rounds"]
        ]
        out[f"{style} | {constraint}"] = {
            "runs": runs,
            "same_text_in_every_process": all(t == texts[0] for t in texts),
        }
    return out


def by_fact(validity: Mapping) -> dict:
    """Per cell of the first process: how often each fact is right, and what `resolved` said. The
    other processes gave the same text, which `validity_figures` checks."""
    out = {}
    for style, constraint in CELLS:
        name = f"{style} | {constraint}"
        right, said = dict.fromkeys(ex.FIELDS, 0), {"true": 0, "false": 0, "neither": 0}
        for r in validity["rounds"][0]["cells"][name]["replies"]:
            facts = ex.task(r["task"])[1]
            found = ex.judge(r["text"], facts)["fields"]
            for f in ex.FIELDS:
                right[f] += found[f]
            value = ex.stated(r["text"], "resolved")
            said["neither" if type(value) is not bool else json.dumps(value)] += 1
        out[name] = {"right": right, "resolved_said": said}
    return out


def fence_figures(fence: Mapping) -> dict:
    """Each count in each process: what was generated against what was returned."""
    out = {}
    for name in FENCE:
        runs = []
        for data in fence["rounds"]:
            replies = data[name]
            verdicts = [ex.judge(r["text"], ex.task(r["task"])[1]) for r in replies]
            runs.append(
                {
                    "replies": len(replies),
                    "generated_with_fence": sum("```" in r["generated"] for r in replies),
                    "returned_with_fence": sum("```" in r["text"] for r in replies),
                    "fits": sum(v["fits"] for v in verdicts),
                    "correct": sum(v["correct"] for v in verdicts),
                    "forced": sum(r["forced"] for r in replies),
                    "most_forced_in_a_reply": max(r["forced"] for r in replies),
                    "replies_with_none": sum(r["forced"] == 0 for r in replies),
                    "tokens": sum(r["tokens"] for r in replies),
                }
            )
        out[name] = runs
    return out


def speed_figures(speed: Mapping, forced: Mapping) -> dict:
    """Per condition: decode rate, time per token and time to first token over the processes, and
    the extra time per token and per forced token against the same process's own base."""
    out = {}

    def own(data: Mapping, name: str, key: str) -> float:
        rows = sorted(r[key] for r in data["conditions"][name]["requests"])
        return rows[len(rows) // 2]

    for name in SPEED:
        rounds = speed["rounds"]
        drifted = sum(bool(d["conditions"][name]["probe"]["drift"]) for d in rounds)
        entry = {
            "decode_tps": across_runs([own(d, name, "decode_tps") for d in rounds]),
            "ttft_s": across_runs([own(d, name, "ttft_s") for d in rounds]),
            "drifted_runs": drifted,
            "forced_share": forced["speed"][name]["forced"] / forced["speed"][name]["tokens"],
        }
        for key in ("decode_tps", "ttft_s"):
            entry[key]["stable"] = entry[key]["stable"] and not drifted
        entry["ms_per_token"] = 1000 / entry["decode_tps"]["median"]
        if name in BASE:
            added = [
                1000 / own(d, name, "decode_tps") - 1000 / own(d, BASE[name], "decode_tps")
                for d in rounds
            ]
            share = entry["forced_share"]
            entry["added_ms_per_token"] = {
                "median": sorted(added)[len(added) // 2],
                "min": min(added),
                "max": max(added),
            }
            entry["added_ms_per_forced_token"] = (
                entry["added_ms_per_token"]["median"] / share if share else None
            )
        out[name] = entry
    for name, base in BASE.items():
        out[name]["speed_against_base"] = (
            out[name]["decode_tps"]["median"] / out[base]["decode_tps"]["median"]
        )
        out[name]["comparison_stable"] = (
            out[name]["decode_tps"]["stable"] and out[base]["decode_tps"]["stable"]
        )
    out[ANYTHING]["same_text_as_base"] = all(
        [r["text_sha256"] for r in d["conditions"][ANYTHING]["requests"]]
        == [r["text_sha256"] for r in d["conditions"][FREE]["requests"]]
        for d in speed["rounds"]
    )
    return out


PREDICTIONS = {
    "1": "Asked, no constraint: at most half fit the schema as they are",
    "2": "Asked, no constraint: at least 80% parse once a code fence is removed",
    "3": "Schema: every reply fits, asked or not",
    "4": "Any JSON, not asked: at least 95% parse and at most 10% fit the schema",
    "5": "Not asked, no constraint: no reply parses",
    "6": "Asked: correct replies under the schema within 10 points of no constraint",
    "7": "Under the schema, asking adds at least 10 points of correct replies",
    "8": "A grammar allowing any text: same text, at most 5% more time per token",
    "9": "Dictated letters: 1 to 10 ms more for each forced token",
    "10": "Records under a schema: at least 0.9 of the unconstrained speed",
    "11": "Toy: the cached mask needs at most a fifth of a full scan's steps",
    "12": "Toy, 64 tokens: plain mask completes under half, budget-aware all",
}


def _within(label: str, values: Sequence[float], low: float, high: float) -> dict:
    ok = all(low <= v <= high for v in values)
    seen = f"{min(values):.3g}" + ("" if len(values) == 1 else f" to {max(values):.3g}")
    limits = f"at least {low:g}" if high == float("inf") else f"{low:g} to {high:g}"
    return {"ok": ok, "text": f"{label}: {seen} (predicted {limits})"}


def judge(validity: Mapping, speed: Mapping, toy: Mapping) -> list[dict]:
    inf = float("inf")

    def share(cell: str, key: str) -> list[float]:
        return [100 * r[key] / r["replies"] for r in validity[cell]["runs"]]

    def difference(a: str, b: str) -> list[float]:
        pairs = zip(share(a, "correct"), share(b, "correct"), strict=True)
        return [x - y for x, y in pairs]

    slower = 1 / speed[ANYTHING]["speed_against_base"]
    steps = toy["work"]["steps_per_token"]
    at_64, seeds = toy["completion"]["complete"]["64"], toy["completion"]["seeds"]
    checks = {
        "1": [_within("fit (%)", share("asked | none", "fits"), 0, 50)],
        "2": [_within("parse (%)", share("asked | none", "parses_unfenced"), 80, 100)],
        "3": [
            _within(f"{s}, fit (%)", share(f"{s} | schema", "fits"), 100, 100) for s in ex.STYLES
        ],
        "4": [
            _within("parse (%)", share("unasked | any JSON", "parses"), 95, 100),
            _within("fit (%)", share("unasked | any JSON", "fits"), 0, 10),
        ],
        "5": [_within("parse (%)", share("unasked | none", "parses"), 0, 0)],
        "6": [
            _within("difference (points)", difference("asked | schema", "asked | none"), -10, 10)
        ],
        "7": [
            _within(
                "difference (points)", difference("asked | schema", "unasked | schema"), 10, inf
            )
        ],
        "8": [
            _within("time per token, ratio", [slower], 0, 1.05),
            {
                "ok": speed[ANYTHING]["same_text_as_base"],
                "text": "same text: " + ("yes" if speed[ANYTHING]["same_text_as_base"] else "no"),
            },
        ],
        "9": [_within("ms", [speed[DICTATED]["added_ms_per_forced_token"] or 0], 1, 10)],
        "10": [_within("speed ratio", [speed[RECORDS_SCHEMA]["speed_against_base"]], 0.9, inf)],
        "11": [_within("cached / scan", [steps["cached trie"] / steps["scan"]], 0, 0.2)],
        "12": [
            _within("plain, complete (%)", [100 * at_64["plain mask"] / seeds], 0, 49.9),
            _within("budget-aware (%)", [100 * at_64["budget-aware mask"] / seeds], 100, 100),
        ],
    }
    needs = {"8": ANYTHING, "9": DICTATED, "10": RECORDS_SCHEMA}
    verdicts = []
    for number, text in PREDICTIONS.items():
        shaky = number in needs and not speed[needs[number]]["comparison_stable"]
        ok = all(c["ok"] for c in checks[number])
        verdicts.append(
            {
                "number": number,
                "prediction": text,
                "outcome": "not judged" if shaky else "held" if ok else "failed",
                "checks": checks[number],
            }
        )
    return verdicts


def analyze(
    validity: Mapping, speed: Mapping, forced: Mapping, fence: Mapping, toy: Mapping
) -> dict:
    v, s = validity_figures(validity), speed_figures(speed, forced)
    steps = [
        c["neighbours"]["contended"] for d in speed["rounds"] for c in d["conditions"].values()
    ]
    return {
        "validity": v,
        "by_fact": by_fact(validity),
        "reports_resolved": sum(
            ex.task(r["task"])[1]["resolved"]
            for r in validity["rounds"][0]["cells"]["asked | none"]["replies"]
        ),
        "fence": fence_figures(fence),
        "validity_steps_drifted": sum(
            bool(c["probe"]["drift"]) for d in validity["rounds"] for c in d["cells"].values()
        ),
        "speed": s,
        "forced_in_extraction": forced["validity"],
        "speed_steps": len(steps),
        "speed_steps_contended": sum(steps),
        "speed_steps_drifted": sum(s[name]["drifted_runs"] for name in SPEED),
        "verdicts": judge(v, s, toy),
    }


# ------------------------------------------------------------------------- the tables


def _count(runs: Sequence[Mapping], key: str) -> str:
    low, high = min(r[key] for r in runs), max(r[key] for r in runs)
    return f"{low}" if low == high else f"{low} to {high}"


def validity_table(a: Mapping) -> str:
    rows = []
    for style, constraint in CELLS:
        runs = a["validity"][f"{style} | {constraint}"]["runs"]
        keys = ("parses", "fits", "parses_unfenced", "fits_unfenced", "correct", "cut_off")
        rows.append([style, constraint, *(_count(runs, k) for k in keys)])
    headers = ["JSON", "Constraint", "Parse as they are", "Fit the schema", "Parse, fence removed"]
    return md([*headers, "Fit, fence removed", "All five facts right", "Cut off"], rows)


def forced_table(a: Mapping) -> str:
    rows = [
        (
            *cell.split(" | "),
            f["tokens"],
            f["forced"],
            f"{100 * f['forced'] / f['tokens']:.1f}",
            f["replies_with_none"],
        )
        for cell, f in a["forced_in_extraction"].items()
    ]
    headers = ["JSON", "Constraint", "Tokens", "Forced", "Forced (%)"]
    return md([*headers, f"Replies of {TASKS} with none forced"], rows)


def fact_table(a: Mapping) -> str:
    rows = []
    for style, constraint in CELLS:
        f = a["by_fact"][f"{style} | {constraint}"]
        said = f["resolved_said"]
        values = f"{said['true']} / {said['false']} / {said['neither']}"
        rows.append([style, constraint, *f["right"].values(), values])
    names = [f"`{n}`" for n in ex.FIELDS]
    headers = ["JSON", "Constraint", *names, "`resolved` said true / false / neither"]
    return md(headers, rows)


def fence_table(a: Mapping) -> str:
    keys = ("generated_with_fence", "returned_with_fence", "fits", "correct", "forced")
    keys += ("replies_with_none", "tokens")
    rows = [[n, *(_count(runs, k) for k in keys)] for n, runs in a["fence"].items()]
    headers = ["Constraint", "Fence generated", "Fence returned", "Fit the schema"]
    headers += ["All five facts right", "Forced tokens", "Replies with none forced", "Tokens"]
    return md(headers, rows)


def _mark(stable: bool) -> str:
    return "" if stable else " (unstable)"


def speed_table(a: Mapping) -> str:
    rows = []
    for name in SPEED:
        s = a["speed"][name]
        tps, first = s["decode_tps"], s["ttft_s"]
        row = [
            LABELS[name],
            f"{100 * s['forced_share']:.1f}",
            f"{tps['median']:.1f}{_mark(tps['stable'])}",
            f"{tps['min']:.1f} to {tps['max']:.1f}",
            f"{1000 * first['median']:.0f}{_mark(first['stable'])}",
        ]
        if name in BASE:
            mark = _mark(s["comparison_stable"])
            per = s["added_ms_per_forced_token"]
            row += [
                f"{s['speed_against_base']:.2f}{mark}",
                f"{s['added_ms_per_token']['median']:.2f}{mark}",
                "none forced" if per is None else f"{per:.2f}{mark}",
            ]
        else:
            row += ["", "", ""]
        rows.append(row)
    return md(
        [
            "Reply and grammar",
            "Forced tokens (%)",
            "Decode (tokens/s)",
            "Range",
            "First text (ms)",
            "Speed against no grammar",
            "Added ms per token",
            "Added ms per forced token",
        ],
        rows,
    )


def completion_table(toy: Mapping) -> str:
    c = toy["completion"]
    names = ("no mask", "plain mask", "budget-aware mask")
    rows = [
        [budget, *(f"{100 * row[n] / c['seeds']:.1f}" for n in names)]
        for budget, row in c["complete"].items()
    ]
    return md(["Token budget", *(f"{n[0].upper()}{n[1:]} (%)" for n in names)], rows)


def work_table(toy: Mapping) -> str:
    w = toy["work"]
    scan = w["steps_per_token"]["scan"]
    rows = [(n, f"{v:.1f}", f"{v / scan:.2f}") for n, v in w["steps_per_token"].items()]
    rows += [
        (f"check first, scan if refused, {float(a):.0%} accepted", f"{v:.1f}", f"{v / scan:.2f}")
        for a, v in w["lazy_steps_per_token"].items()
    ]
    return md(["Mask", "Character steps per token", "Against a scan"], rows)


def distribution_table(toy: Mapping) -> str:
    d = toy["distribution"]
    rows = [(t, f"{d['masked'][t]:.3f}", f"{d['conditional'][t]:.3f}") for t in d["masked"]]
    return md(["Reply", "Token masking", "The model, given a valid reply"], rows)


def verdict_table(a: Mapping) -> str:
    rows = [
        (v["number"], v["prediction"], v["outcome"], "; ".join(c["text"] for c in v["checks"]))
        for v in a["verdicts"]
    ]
    return md(["#", "Prediction", "Outcome", "Seen"], rows)


def render(a: Mapping, toy: Mapping) -> str:
    return "\n\n".join(
        [
            f"### Validity: replies out of {TASKS}, the same or the range in three processes (M)",
            validity_table(a),
            "### How often the schema overruled the model (M)",
            forced_table(a),
            f"### Right answers by fact, out of {TASKS} (M)",
            fact_table(a),
            "### Asked, schema: the server's response format against a bare grammar (M)",
            fence_table(a),
            "### Speed of one stream (M)",
            speed_table(a),
            f"### Toy decoder: complete, valid replies by token budget, {SEEDS} seeds (S)",
            completion_table(toy),
            "### Toy decoder: work to find the allowed tokens (S)",
            work_table(toy),
            "### Toy example: masking changes the odds (S)",
            distribution_table(toy),
            "### The twelve predictions",
            verdict_table(a),
        ]
    )


def dump(data: object) -> str:
    return json.dumps(data, indent=1) + "\n"
