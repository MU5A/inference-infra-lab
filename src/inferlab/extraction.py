"""Synthetic extraction tasks with known answers, for judging constrained output.

Each task is a short invented incident report and the five facts it states. The same report is asked
about in two ways: `asked` spells out the JSON object wanted, `unasked` puts the question in plain
words and never mentions JSON. A reply is judged three times over: does it parse, does it have the
right shape, and are the facts right. The shape check is written without any grammar.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Mapping

SERVICES = ("billing", "search", "login", "upload", "email", "reports", "gateway", "catalog")
SEVERITIES = ("low", "medium", "high", "critical")
SCHEMA = {
    "type": "object",
    "properties": {
        "ticket": {"type": "integer"},
        "service": {"type": "string", "enum": list(SERVICES)},
        "severity": {"type": "string", "enum": list(SEVERITIES)},
        "minutes_down": {"type": "integer"},
        "resolved": {"type": "boolean"},
    },
    "required": ["ticket", "service", "severity", "minutes_down", "resolved"],
    "additionalProperties": False,
}
FIELDS = tuple(SCHEMA["required"])
STYLES = ("asked", "unasked")

_ASK = {
    "asked": (
        "Extract the facts from the report as a JSON object with exactly these keys: "
        '"ticket" (integer), "service" (one of '
        + ", ".join(f'"{s}"' for s in SERVICES)
        + '), "severity" (one of '
        + ", ".join(f'"{s}"' for s in SEVERITIES)
        + '), "minutes_down" (integer) and "resolved" (true or false). '
        "Reply with the JSON object only."
    ),
    "unasked": (
        "Which ticket is this, which service was affected, how severe was it, for how many "
        "minutes was it down, and is it resolved?"
    ),
}


def task(number: int) -> tuple[str, dict]:
    """Report `number` and its facts. A second number and a second duration are there to mislead."""
    rng = random.Random(number)
    facts = {
        "ticket": rng.randint(1000, 9999),
        "service": rng.choice(SERVICES),
        "severity": rng.choice(SEVERITIES),
        "minutes_down": rng.randint(3, 240),
        "resolved": rng.random() < 0.5,
    }
    sentences = [
        f"Ticket {facts['ticket']} concerns the {facts['service']} service.",
        f"The team rated its severity as {facts['severity']}.",
        f"Users could not reach the service for {facts['minutes_down']} minutes.",
        "The problem has been fixed." if facts["resolved"] else "The problem is still open.",
        f"A colleague looked at {rng.randint(2, 9)} older tickets and took a "
        f"{rng.randint(10, 20)} minute break.",
    ]
    rng.shuffle(sentences)
    return " ".join(sentences), facts


def prompt(number: int, style: str) -> str:
    return f"Incident report: {task(number)[0]}\n\n{_ASK[style]}"


def unfence(text: str) -> str:
    """The inside of the first Markdown code fence, or the text itself if there is none."""
    found = re.search(r"```[a-zA-Z]*\s*\n(.*?)```", text, re.DOTALL)
    return found.group(1) if found else text


def _parse(text: str) -> tuple[bool, object]:
    def refuse(name: str):
        raise ValueError(f"{name} is not JSON")

    try:
        return True, json.loads(text, parse_constant=refuse)
    except ValueError:
        return False, None


def stated(text: str, field: str) -> object:
    """What the reply gives for `field`, or None if it is not an object or has no such key."""
    value = _parse(unfence(text))[1]
    return value.get(field) if isinstance(value, dict) else None


def fits(value: object) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == set(FIELDS)
        and type(value["ticket"]) is int
        and type(value["minutes_down"]) is int
        and value["service"] in SERVICES
        and value["severity"] in SEVERITIES
        and type(value["resolved"]) is bool
    )


def judge(text: str, facts: Mapping) -> dict:
    """`parses` and `fits` take the reply as it is; the `_unfenced` pair takes it out of a code
    fence first. `right_fields` counts right facts in the unfenced object, and `correct` needs the
    right shape and all five of them."""
    parses, value = _parse(text)
    parses_unfenced, inner = _parse(unfence(text))
    found = inner if isinstance(inner, dict) else {}
    fields = {f: type(found.get(f)) is type(facts[f]) and found[f] == facts[f] for f in FIELDS}
    right = sum(fields.values())
    return {
        "parses": parses,
        "fits": parses and fits(value),
        "parses_unfenced": parses_unfenced,
        "fits_unfenced": parses_unfenced and fits(inner),
        "fields": fields,
        "right_fields": right,
        "correct": parses_unfenced and fits(inner) and right == len(FIELDS),
    }
