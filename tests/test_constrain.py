"""The toy constrained decoder: known texts, agreement of the masks, and every output parses."""

from __future__ import annotations

import json
import math
import random

import pytest

from inferlab import constrain as cd

RECORD = {
    "type": "object",
    "properties": {
        "ticket": {"type": "integer"},
        "service": {"enum": ["low", "high"]},
        "note": {"type": "string"},
        "open": {"type": "boolean"},
    },
    "required": ["ticket", "service", "note", "open"],
    "additionalProperties": False,
}
RECORDS = {"type": "array", "items": RECORD, "minItems": 1, "maxItems": 3}


@pytest.fixture(scope="module")
def vocabulary():
    return cd.Vocabulary(cd.toy_vocabulary())


def fits(value) -> bool:
    """Written without the grammar, so that it can disagree with it."""
    return (
        isinstance(value, list)
        and 1 <= len(value) <= 3
        and all(
            list(r) == ["ticket", "service", "note", "open"]
            and type(r["ticket"]) is int
            and r["service"] in ("low", "high")
            and isinstance(r["note"], str)
            and type(r["open"]) is bool
            for r in value
        )
    )


@pytest.mark.parametrize(
    "schema, good, bad",
    [
        ({"type": "integer"}, ["0", "-7", "120"], ["", "-", "01", "1.5", "+1", "1 "]),
        ({"type": "boolean"}, ["true", "false"], ["True", "tru", "truee", "null"]),
        ({"type": "null"}, ["null"], ["", "nul"]),
        ({"type": "string"}, ['""', '"a b"', '"\\""', '"\\\\"'], ['"', "a", '"a"b"', '"\\a"']),
        ({"enum": ["low", 3, None]}, ['"low"', "3", "null"], ["low", '"3"', '"lo"']),
        (
            {"type": "array", "items": {"type": "null"}, "minItems": 2, "maxItems": 3},
            ["[null,null]", "[null,null,null]"],
            ["[]", "[null]", "[null,null,null,null]", "[null,null,]"],
        ),
        (
            {"type": "array", "items": {"type": "null"}, "maxItems": 1},
            ["[]", "[null]"],
            ["[null,null]", "[,]"],
        ),
        ({"type": "array", "items": {"type": "null"}, "maxItems": 0}, ["[]"], ["[null]"]),
        (
            {"type": "array", "items": {"type": "null"}, "minItems": 1},
            ["[null]", "[null,null,null,null]"],
            ["[]"],
        ),
        (
            RECORD,
            ['{"ticket":4,"service":"low","note":"","open":true}'],
            [
                '{"ticket":4,"service":"low","note":""}',
                '{"service":"low","ticket":4,"note":"","open":true}',
                '{"ticket":4,"service":"mid","note":"","open":true}',
                '{"ticket":4,"service":"low","note":"","open":true,}',
            ],
        ),
    ],
)
def test_a_schema_accepts_and_refuses_known_texts(schema, good, bad):
    grammar = cd.schema_grammar(schema)
    assert [t for t in good if not grammar.matches(t)] == []
    assert [t for t in bad if grammar.matches(t)] == []


def test_the_json_grammar_nests():
    grammar = cd.json_grammar()
    assert grammar.matches('{"a":[1,{"b":[]},"c"],"d":{}}')
    assert grammar.matches("[" * 40 + "]" * 40)
    assert not grammar.matches("[" * 40 + "]" * 39)
    assert not grammar.matches('{"a":1,}') and not grammar.matches("{a:1}")


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "number"},
        {"type": "string", "maxLength": 3},
        {"type": "integer", "minimum": 0},
        {"enum": []},
        {"type": "object", "properties": {"a": {"type": "null"}}, "additionalProperties": False},
        {"type": "object", "properties": {"a": {"type": "null"}}, "required": ["a"]},
        {"type": "array", "items": {"type": "null"}, "minItems": 2, "maxItems": 1},
    ],
)
def test_what_is_not_supported_is_refused_and_not_ignored(schema):
    with pytest.raises(ValueError):
        cd.schema_grammar(schema)


def test_grammars_without_an_end_are_refused():
    with pytest.raises(ValueError, match="no finite text"):
        cd.Grammar(cd.ref("a"), {"a": cd.seq(cd.lit("x"), cd.ref("a"))})
    left = cd.Grammar(cd.ref("a"), {"a": cd.alt(cd.lit("x"), cd.seq(cd.ref("a"), cd.lit("y")))})
    with pytest.raises(ValueError, match="left-recursive"):
        left.start()


def test_the_shortest_ending_is_counted_by_hand():
    grammar = cd.schema_grammar(RECORD)
    text = '{"ticket":0,"service":"low","note":"","open":true}'
    state = grammar.start()
    assert grammar.characters_to_finish(state) == len(text)
    for done, char in enumerate(text, start=1):
        state = grammar.advance(state, char)
        assert grammar.characters_to_finish(state) == len(text) - done
    assert math.isinf(grammar.characters_to_finish(grammar.advance(state, "x")))
    assert cd.json_grammar().characters_to_finish(cd.json_grammar().start()) == 1


def test_a_token_may_cross_structure_and_must_be_readable_to_its_last_character(vocabulary):
    grammar = cd.schema_grammar(RECORD)
    masker = cd.Masker(grammar, vocabulary)
    allowed = {vocabulary.tokens[t] for t in masker.scan(grammar.start())}
    assert allowed == {"{", '{"'}
    state = grammar.start()
    for char in '{"ticket":1,"service':
        state = grammar.advance(state, char)
    assert {vocabulary.tokens[t] for t in masker.scan(state)} == {'"', '":', '":"'}


@pytest.mark.parametrize("make", [lambda: cd.schema_grammar(RECORDS), cd.json_grammar])
def test_every_mask_gives_the_same_tokens_and_states_for_less_work(make, vocabulary):
    grammar = make()
    scan, walk, cached = (cd.Masker(grammar, vocabulary) for _ in range(3))
    rng = random.Random(3)
    for _ in range(5):
        state = grammar.start()
        for _ in range(25):
            expected = scan.scan(state)
            assert walk.walk(state) == expected == cached.cached(state)
            choices = [t for t in expected if t != vocabulary.end]
            if not choices:
                break
            state = expected[rng.choice(choices)]
    assert cached.steps < walk.steps < scan.steps


def test_the_work_of_a_small_case_is_counted_by_hand():
    grammar = cd.Grammar(cd.lit("ab"))
    vocabulary = cd.Vocabulary(["a", "b", "ab", "abb", "ba"])
    scan, walk = cd.Masker(grammar, vocabulary), cd.Masker(grammar, vocabulary)
    assert set(scan.scan(grammar.start())) == {0, 2}
    assert scan.steps == 1 + 1 + 2 + 3 + 1
    assert set(walk.walk(grammar.start())) == {0, 2}
    assert walk.steps == 4  # a, b after a, b after ab, and b


def test_the_end_token_is_allowed_only_when_the_text_is_complete(vocabulary):
    grammar = cd.json_grammar()
    masker = cd.Masker(grammar, vocabulary)
    assert vocabulary.end not in masker.walk(grammar.start())
    done = grammar.advance(grammar.start(), "7")
    assert vocabulary.end in masker.walk(done) and vocabulary.end in masker.scan(done)


def test_a_vocabulary_that_cannot_spell_the_grammar_is_refused():
    with pytest.raises(ValueError, match="no token of their own"):
        cd.Masker(cd.Grammar(cd.lit("ab")), cd.Vocabulary(["a", "ab"]))
    with pytest.raises(ValueError, match="distinct"):
        cd.Vocabulary(["a", "a"])


def test_every_ended_output_parses_and_fits_whatever_the_model_wants(vocabulary):
    decoder = cd.Decoder(cd.Masker(cd.schema_grammar(RECORDS), vocabulary))
    model = cd.random_model(len(vocabulary))
    ended = cut = 0
    for seed in range(80):
        out = decoder.run(model, 80, random.Random(seed))
        if out["ended"]:
            ended += 1
            assert fits(json.loads(out["text"])), out["text"]
        else:
            cut += 1
            assert out["tokens"] == 80
    assert ended and cut  # both kinds were exercised


@pytest.mark.parametrize("extra", [0, 1, 7, 60])
def test_with_a_budget_aware_mask_every_output_parses_at_any_sufficient_budget(vocabulary, extra):
    grammar = cd.schema_grammar(RECORDS)
    decoder = cd.Decoder(cd.Masker(grammar, vocabulary), budget_aware=True)
    least = grammar.characters_to_finish(grammar.start()) + 1
    model = cd.random_model(len(vocabulary))
    for seed in range(20):
        out = decoder.run(model, least + extra, random.Random(seed))
        assert out["ended"] and out["tokens"] <= least + extra
        assert fits(json.loads(out["text"])), out["text"]
    with pytest.raises(ValueError, match="too small"):
        decoder.run(model, least - 1, random.Random(0))


def test_any_json_parses_too(vocabulary):
    decoder = cd.Decoder(cd.Masker(cd.json_grammar(), vocabulary), budget_aware=True)
    model = cd.random_model(len(vocabulary))
    texts = [decoder.run(model, 30, random.Random(s))["text"] for s in range(200)]
    kinds = {type(json.loads(t)) for t in texts}
    assert {dict, list, str, int} <= kinds


def test_the_same_model_without_a_mask_does_not_produce_the_schema(vocabulary):
    model = cd.random_model(len(vocabulary))
    grammar = cd.schema_grammar(RECORDS)
    texts = [cd.unconstrained(model, vocabulary, 80, random.Random(s)) for s in range(50)]
    assert not any(grammar.matches(t) for t in texts)


def test_drawing_first_and_masking_on_refusal_gives_the_masked_distribution_exactly():
    rng = random.Random(1)
    for _ in range(50):
        logits = [rng.gauss(0, 2) for _ in range(12)]
        allowed = sorted(rng.sample(range(12), rng.randint(1, 12)))
        lazy = cd.propose_then_mask(cd.softmax(logits, range(12)), allowed)
        assert lazy == pytest.approx(cd.softmax(logits, allowed))
        assert sum(lazy) == pytest.approx(1)
    with pytest.raises(ValueError):
        cd.softmax([0.0], [])
    with pytest.raises(ValueError):
        cd.propose_then_mask([1.0, 0.0], [1])


def test_masking_is_not_the_same_as_conditioning_on_a_valid_text():
    out = cd.masked_against_conditional([["a", "x"], ["b"]], {"a": 0.5, "b": 0.4, "x": 0.1})
    assert out["masked"] == pytest.approx({"ax": 5 / 9, "b": 4 / 9})
    assert out["conditional"] == pytest.approx({"ax": 1 / 9, "b": 8 / 9})
    with pytest.raises(ValueError, match="beginning"):
        cd.masked_against_conditional([["a"], ["a", "x"]], {"a": 0.5, "x": 0.5})
