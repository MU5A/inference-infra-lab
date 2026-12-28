"""Constrained decoding from scratch: a character grammar, token masks and a decoder.

A grammar is written with five kinds of node. A parse state is a set of stacks, and a stack is the
tuple of nodes still to be matched, so a state is hashable and nested structures need no special
case. A token is allowed in a state if all of its characters can be read one after another.

Three ways to find the allowed tokens give the same answer for different work, counted as character
steps (one state advanced by one character):

- scan: spell every token of the vocabulary
- trie: walk a prefix tree of the vocabulary, so shared beginnings are read once
- cached trie: walk each distinct state once and remember the answer

A fourth way, `propose_then_mask`, is what llama.cpp's sampler does: sample from the whole
vocabulary, check only that token, and build the mask only if it is refused.

Masking alone does not promise a complete reply, because the token budget can run out inside one.
`Decoder` can also be budget-aware: it refuses any token after which the shortest ending no longer
fits. Because every character is also a token of its own, that never leaves it without a choice.
"""

from __future__ import annotations

import json
import math
import random
import string
from collections.abc import Callable, Mapping, Sequence

Node = tuple
Stack = tuple
State = frozenset

EMPTY: Node = ("seq", ())
SUPPORTED = {
    "object": {"type", "properties", "required", "additionalProperties"},
    "array": {"type", "items", "minItems", "maxItems"},
    "string": {"type"},
    "integer": {"type"},
    "boolean": {"type"},
    "null": {"type"},
}
TEXT = string.ascii_letters + string.digits + " .,:-"


def chars(allowed: str) -> Node:
    return ("chars", frozenset(allowed))


def seq(*nodes: Node) -> Node:
    return ("seq", nodes)


def alt(*nodes: Node) -> Node:
    return ("alt", nodes)


def star(node: Node) -> Node:
    return ("star", node)


def ref(name: str) -> Node:
    return ("ref", name)


def lit(text: str) -> Node:
    return seq(*(chars(c) for c in text))


class Grammar:
    MAX_DEPTH = 1000  # a rule that calls itself before reading a character grows without end

    def __init__(self, root: Node, rules: Mapping[str, Node] | None = None):
        self.rules = dict(rules or {})
        self.root = root
        self._shortest_rule = self._solve_rules()
        self._to_finish: dict[State, float] = {}  # the same states come back again and again
        if math.isinf(self._shortest(root)):
            raise ValueError("no finite text matches this grammar")

    def start(self) -> State:
        return self._expand([(self.root,)])

    def _expand(self, stacks: Sequence[Stack]) -> State:
        """Unfold until every stack is finished or begins with a character set."""
        ready, seen, todo = set(), set(stacks), list(stacks)
        while todo:
            stack = todo.pop()
            if not stack or stack[0][0] == "chars":
                ready.add(stack)
                continue
            (kind, body), rest = stack[0], stack[1:]
            if kind == "seq":
                following = [(*body, *rest)]
            elif kind == "alt":
                following = [(option, *rest) for option in body]
            elif kind == "star":
                following = [rest, (body, stack[0], *rest)]
            else:
                following = [(self.rules[body], *rest)]
            for new in following:
                if len(new) > self.MAX_DEPTH:
                    raise ValueError("the grammar is left-recursive or nested too deeply")
                if new not in seen:
                    seen.add(new)
                    todo.append(new)
        return frozenset(ready)

    def advance(self, state: State, char: str) -> State:
        """The state after `char`. An empty state means the text cannot be continued."""
        return self._expand([s[1:] for s in state if s and char in s[0][1]])

    def complete(self, state: State) -> bool:
        return () in state

    def matches(self, text: str) -> bool:
        state = self.start()
        for char in text:
            state = self.advance(state, char)
        return self.complete(state)

    def _shortest(self, node: Node) -> float:
        kind, body = node
        if kind == "chars":
            return 1 if body else math.inf
        if kind == "seq":
            return sum(self._shortest(n) for n in body)
        if kind == "alt":
            return min((self._shortest(n) for n in body), default=math.inf)
        return 0 if kind == "star" else self._shortest_rule[body]

    def _solve_rules(self) -> dict[str, float]:
        self._shortest_rule = dict.fromkeys(self.rules, math.inf)
        while True:
            new = {name: self._shortest(node) for name, node in self.rules.items()}
            if new == self._shortest_rule:
                return new
            self._shortest_rule = new

    def characters_to_finish(self, state: State) -> float:
        """The fewest further characters that complete the text; infinite for a dead state."""
        if state not in self._to_finish:
            fewest = min((sum(self._shortest(n) for n in s) for s in state), default=math.inf)
            self._to_finish[state] = fewest
        return self._to_finish[state]

    def alphabet(self) -> set[str]:
        found: set[str] = set()
        todo = [self.root, *self.rules.values()]
        while todo:
            kind, body = todo.pop()
            if kind == "chars":
                found |= body
            elif kind in ("seq", "alt"):
                todo.extend(body)
            elif kind == "star":
                todo.append(body)
        return found


# ------------------------------------------------------------------ grammars for JSON

_DIGIT = chars(string.digits)
_INTEGER = seq(alt(EMPTY, lit("-")), alt(lit("0"), seq(chars("123456789"), star(_DIGIT))))
_STRING = seq(lit('"'), star(alt(chars(TEXT), seq(lit("\\"), chars('"\\n')))), lit('"'))


def _listed(item: Node, low: int, high: int | None) -> Node:
    """Comma-separated repetitions of `item`, `low` to `high` of them."""
    more = seq(lit(","), item)
    if high is None:
        tail = star(more)
    else:
        tail = EMPTY
        for _ in range(high - max(low, 1)):
            tail = alt(EMPTY, seq(more, tail))
    some = seq(item, *[more] * (max(low, 1) - 1), tail)
    if high == 0:
        return EMPTY
    return some if low else alt(EMPTY, some)


def schema_node(schema: Mapping) -> Node:
    """A node for a small part of JSON Schema. Anything else is refused, not ignored."""
    if "enum" in schema:
        if set(schema) - {"enum", "type"} or not schema["enum"]:
            raise ValueError(f"unsupported enum: {dict(schema)}")
        return alt(*(lit(json.dumps(v)) for v in schema["enum"]))
    kind = schema.get("type")
    if kind not in SUPPORTED or set(schema) - SUPPORTED[kind]:
        raise ValueError(f"unsupported schema: {dict(schema)}")
    if kind == "object":
        names = list(schema.get("properties", {}))
        if sorted(schema.get("required", [])) != sorted(names) or (
            schema.get("additionalProperties") is not False
        ):
            raise ValueError("every property must be required and no others allowed")
        parts = []
        for name in names:
            comma = "," if parts else ""
            parts.append(lit(comma + json.dumps(name) + ":"))
            parts.append(schema_node(schema["properties"][name]))
        return seq(lit("{"), *parts, lit("}"))
    if kind == "array":
        low, high = schema.get("minItems", 0), schema.get("maxItems")
        if low < 0 or (high is not None and high < low):
            raise ValueError("maxItems is below minItems")
        return seq(lit("["), _listed(schema_node(schema["items"]), low, high), lit("]"))
    return {
        "string": _STRING,
        "integer": _INTEGER,
        "boolean": alt(lit("true"), lit("false")),
        "null": lit("null"),
    }[kind]


def schema_grammar(schema: Mapping) -> Grammar:
    return Grammar(schema_node(schema))


def json_grammar() -> Grammar:
    """Any JSON value over the toy alphabet, nested to any depth, without spaces or fractions."""
    value = ref("value")
    member = seq(_STRING, lit(":"), value)
    rules = {
        "value": alt(
            seq(lit("{"), _listed(member, 0, None), lit("}")),
            seq(lit("["), _listed(value, 0, None), lit("]")),
            _STRING,
            _INTEGER,
            *(lit(w) for w in ("true", "false", "null")),
        )
    }
    return Grammar(value, rules)


# --------------------------------------------------------------------- the vocabulary

_MERGED = (
    '{"', '":', '","', '"}', '":"', '",', '},{"', "}]", "[{", '[{"', "true", "false", "null",
    "ticket", "tick", "et", "service", "serv", "ice", "note", "resolved", "resolve", "open",
    "low", "high", "10", "12", "100", "the ", "and ", "is ", "er", "in", "on", "re", "\\n",
    '\\"', "Sure, ", "Here is ", "```", "```json", "\n", "\n\n", "**", "# ", "' ", "'", "}}", "]]",
)  # fmt: skip


def toy_vocabulary() -> list[str]:
    """Single characters first, then merged pieces that cross structural borders, as real
    tokenizers have, and pieces that no JSON reply may contain."""
    singles = dict.fromkeys(TEXT + '{}[]",:\\-')
    return [*singles, *_MERGED]


class Vocabulary:
    def __init__(self, tokens: Sequence[str]):
        if len(set(tokens)) != len(tokens) or not all(tokens):
            raise ValueError("tokens must be distinct and not empty")
        self.tokens = list(tokens)
        self.end = len(tokens)  # the id of the end token, which has no text
        self.trie: dict = {}
        for number, token in enumerate(self.tokens):
            node = self.trie
            for char in token:
                node = node.setdefault(char, {})
            node[""] = number

    def __len__(self) -> int:
        return len(self.tokens) + 1

    def text(self, ids: Sequence[int]) -> str:
        return "".join(self.tokens[i] for i in ids if i != self.end)


# ------------------------------------------------------------------------- the masks


class Masker:
    """The tokens allowed in a state, with the state each leads to, and the work it took."""

    def __init__(self, grammar: Grammar, vocabulary: Vocabulary):
        missing = grammar.alphabet() - set(vocabulary.tokens)
        if missing:
            raise ValueError(f"these characters have no token of their own: {sorted(missing)}")
        self.grammar, self.vocabulary = grammar, vocabulary
        self.steps = 0
        self._cache: dict[State, dict[int, State]] = {}

    def check(self, state: State, token: int) -> State:
        """The state after `token`; empty if it is not allowed. The end token leads to {()}."""
        if token == self.vocabulary.end:
            return State([()]) if self.grammar.complete(state) else State()
        for char in self.vocabulary.tokens[token]:
            self.steps += 1
            state = self.grammar.advance(state, char)
            if not state:
                break
        return state

    def scan(self, state: State) -> dict[int, State]:
        found = {t: self.check(state, t) for t in range(len(self.vocabulary))}
        return {t: s for t, s in found.items() if s}

    def walk(self, state: State) -> dict[int, State]:
        found: dict[int, State] = {}
        if self.grammar.complete(state):
            found[self.vocabulary.end] = State([()])
        todo = [(self.vocabulary.trie, state)]
        while todo:
            node, here = todo.pop()
            for char, below in node.items():
                if char == "":
                    found[below] = here
                    continue
                self.steps += 1
                after = self.grammar.advance(here, char)
                if after:
                    todo.append((below, after))
        return found

    def cached(self, state: State) -> dict[int, State]:
        if state not in self._cache:
            self._cache[state] = self.walk(state)
        return self._cache[state]


def softmax(logits: Sequence[float], allowed: Sequence[int]) -> list[float]:
    """Probabilities over the whole vocabulary, zero outside `allowed`."""
    if not allowed:
        raise ValueError("no token is allowed")
    top = max(logits[i] for i in allowed)
    out = [0.0] * len(logits)
    for i in allowed:
        out[i] = math.exp(logits[i] - top)
    total = sum(out)
    return [p / total for p in out]


def propose_then_mask(free: Sequence[float], allowed: Sequence[int]) -> list[float]:
    """The exact distribution of: draw from `free`; if refused, draw again from the masked one."""
    kept = sum(free[i] for i in allowed)
    if kept <= 0:
        raise ValueError("no allowed token has any probability")
    refused = 1 - kept
    out = [0.0] * len(free)
    for i in allowed:
        out[i] = free[i] + refused * free[i] / kept
    return out


# ----------------------------------------------------------------------- the decoder

Model = Callable[[Sequence[int], random.Random], Sequence[float]]


def random_model(size: int, spread: float = 3.0) -> Model:
    """A stand-in for a language model that knows nothing: fresh random logits at every step."""

    def logits(_so_far: Sequence[int], rng: random.Random) -> list[float]:
        return [rng.gauss(0, spread) for _ in range(size)]

    return logits


class Decoder:
    def __init__(self, masker: Masker, *, budget_aware: bool = False):
        self.masker = masker
        self.budget_aware = budget_aware

    def run(self, model: Model, budget: int, rng: random.Random) -> dict:
        """Decode until the end token or until `budget` tokens, the end token included."""
        grammar, vocabulary = self.masker.grammar, self.masker.vocabulary
        state = grammar.start()
        if self.budget_aware and grammar.characters_to_finish(state) + 1 > budget:
            raise ValueError("the budget is too small for the shortest text plus the end token")
        ids: list[int] = []
        while len(ids) < budget:
            allowed = self.masker.cached(state)
            if self.budget_aware:
                left = budget - len(ids) - 1
                allowed = {
                    t: s
                    for t, s in allowed.items()
                    if t == vocabulary.end or grammar.characters_to_finish(s) + 1 <= left
                }
            weights = softmax(model(ids, rng), list(allowed))
            token = rng.choices(range(len(weights)), weights)[0]
            ids.append(token)
            if token == vocabulary.end:
                break
            state = allowed[token]
        return {
            "text": vocabulary.text(ids),
            "tokens": len(ids),
            "ended": ids[-1:] == [vocabulary.end],
        }


def unconstrained(model: Model, vocabulary: Vocabulary, budget: int, rng: random.Random) -> str:
    ids: list[int] = []
    while len(ids) < budget and ids[-1:] != [vocabulary.end]:
        weights = softmax(model(ids, rng), range(len(vocabulary)))
        ids += rng.choices(range(len(weights)), weights)
    return vocabulary.text(ids)


def masked_against_conditional(
    language: Sequence[Sequence[str]], probabilities: Mapping[str, float]
) -> dict[str, dict[str, float]]:
    """For a model that draws tokens independently with fixed `probabilities`, and a finite
    language in which no text begins another: the chance of each text under token masking, and
    under the model itself given that its text is in the language."""
    texts = [tuple(t) for t in language]
    if any(a != b and b[: len(a)] == a for a in texts for b in texts):
        raise ValueError("one text is the beginning of another")
    masked, own = {}, {}
    for text in texts:
        p = q = 1.0
        for i, token in enumerate(text):
            options = {t[i] for t in texts if t[:i] == text[:i]}
            p *= probabilities[token] / sum(probabilities[o] for o in options)
            q *= probabilities[token]
        masked["".join(text)], own["".join(text)] = p, q
    total = sum(own.values())
    return {"masked": masked, "conditional": {t: q / total for t, q in own.items()}}
