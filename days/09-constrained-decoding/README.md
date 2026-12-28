# Day 9: Constrained decoding

**Stage:** 4, Serving engines and constrained decoding. **Label:** M (llama.cpp's grammar and JSON
schema decoding on this machine) and S (a decoder written from scratch over a toy vocabulary).
**Date:** 2026-12-28, an unattended scheduled run.

## Goal

Find out what forcing a model's output into a JSON schema buys, in replies that parse and in replies
that are right, and what it costs in speed. Then build the mechanism, a mask over the vocabulary at
every step, small enough to test completely.

How the results were judged: twelve predictions with fixed limits are in the docstring of
`src/inferlab/constrain_study.py`, committed (3fc7674) before any Day 9 reply or timing was looked
at. All twelve held. Several had generous limits, and prediction 7 held for a reason that has nothing
to do with what it was meant to show (see below).

## Environment

- MacBook Air (Mac15,12): Apple M3, 8 CPU cores, 16 GB, macOS 26.2, Python 3.12.8, on AC power.
- llama.cpp commit cbb1c1c, Metal, all layers on the GPU, one slot, prompt cache off, greedy.
- Qwen2.5-0.5B-Instruct Q4_K_M, 491,400,032 bytes, sha256
  `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`. Nothing was downloaded.
- Before the timed phase: no thermal or performance warning, 74% of memory free, no swap in use.

## How the server does it

From `common/sampling.cpp`: the sampler first picks a token as if there were no grammar and asks the
grammar about that one token. Only if it is refused does it mask the whole vocabulary and pick again.
So there are two costs, a check on every token and a full mask on some. Below, a **forced** token is
one that was not the model's own first choice, counted from log probabilities.

## What I did

1. **60 synthetic incident reports** with five known facts each, asked about in two ways: `asked`
   describes the JSON object wanted, `unasked` never mentions JSON. Each was answered with no
   constraint, with "any JSON" and with the schema, in three server processes (1,080 replies).
2. **Six speed conditions**, three requests of 256 tokens each in three server processes. One grammar
   allows any text (the cost of checking alone) and one dictates random letters (a mask at almost
   every token). A 20 s rest and Day 1's decode probe came before each, and the probe again after.
3. **A count of forced tokens** in a separate untimed pass over the same requests.
4. **A toy decoder** (`src/inferlab/constrain.py`): a character grammar with a stack, three ways to
   find the allowed tokens, a decoder, and a version of it that watches its token budget.
5. **A follow-up on code fences**, added after seeing the results, and a count of right answers by
   fact, also added afterwards.

## Results

Generated from the result files by `scripts/day09_report.py` and embedded verbatim (a test checks
this). "Asked" and "unasked" are the two ways of putting the question.

### Validity: replies out of 60, the same or the range in three processes (M)

| JSON | Constraint | Parse as they are | Fit the schema | Parse, fence removed | Fit, fence removed | All five facts right | Cut off |
|---|---|---|---|---|---|---|---|
| asked | none | 0 | 0 | 60 | 60 | 33 | 0 |
| asked | any JSON | 60 | 60 | 60 | 60 | 33 | 0 |
| asked | schema | 60 | 60 | 60 | 60 | 33 | 0 |
| unasked | none | 0 | 0 | 0 | 0 | 0 | 2 |
| unasked | any JSON | 60 | 0 | 60 | 0 | 0 | 0 |
| unasked | schema | 60 | 60 | 60 | 60 | 26 | 0 |

### How often the schema overruled the model (M)

| JSON | Constraint | Tokens | Forced | Forced (%) | Replies of 60 with none forced |
|---|---|---|---|---|---|
| asked | none | 2789 | 0 | 0.0 | 60 |
| asked | any JSON | 2789 | 0 | 0.0 | 60 |
| asked | schema | 2789 | 0 | 0.0 | 60 |
| unasked | none | 3448 | 0 | 0.0 | 60 |
| unasked | any JSON | 3059 | 162 | 5.3 | 0 |
| unasked | schema | 2849 | 471 | 16.5 | 0 |

### Right answers by fact, out of 60 (M)

| JSON | Constraint | `ticket` | `service` | `severity` | `minutes_down` | `resolved` | `resolved` said true / false / neither |
|---|---|---|---|---|---|---|---|
| asked | none | 60 | 60 | 60 | 59 | 34 | 0 / 60 / 0 |
| asked | any JSON | 60 | 60 | 60 | 59 | 34 | 0 / 60 / 0 |
| asked | schema | 60 | 60 | 60 | 59 | 34 | 0 / 60 / 0 |
| unasked | none | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 60 |
| unasked | any JSON | 0 | 20 | 57 | 0 | 0 | 0 / 0 / 60 |
| unasked | schema | 60 | 60 | 60 | 59 | 26 | 60 / 0 / 0 |

### Asked, schema: the server's response format against a bare grammar (M)

| Constraint | Fence generated | Fence returned | Fit the schema | All five facts right | Forced tokens | Replies with none forced | Tokens |
|---|---|---|---|---|---|---|---|
| response format | 60 | 0 | 60 | 33 | 0 | 60 | 2789 |
| bare grammar | 0 | 0 | 60 | 33 | 60 | 0 | 2549 |

### Speed of one stream (M)

| Reply and grammar | Forced tokens (%) | Decode (tokens/s) | Range | First text (ms) | Speed against no grammar | Added ms per token | Added ms per forced token |
|---|---|---|---|---|---|---|---|
| essay, no grammar | 0.0 | 157.5 | 157.2 to 157.7 | 93 |  |  |  |
| essay, grammar allows any text | 0.0 | 157.7 | 157.6 to 158.3 | 93 | 1.00 | -0.02 | none forced |
| essay, grammar allows only capitals | 2.7 | 151.8 | 151.4 to 151.9 | 108 | 0.96 | 0.23 | 8.57 |
| essay, grammar dictates random letters | 96.6 | 66.4 | 66.0 to 66.6 | 107 | 0.42 | 8.71 | 9.01 |
| list of records, no grammar | 0.0 | 158.9 | 158.4 to 159.0 | 37 |  |  |  |
| list of records, schema | 1.2 | 155.5 | 155.2 to 155.8 | 57 | 0.98 | 0.13 | 11.24 |

### Toy decoder: complete, valid replies by token budget, 200 seeds (S)

| Token budget | No mask (%) | Plain mask (%) | Budget-aware mask (%) |
|---|---|---|---|
| 53 | 0.0 | 20.5 | 100.0 |
| 64 | 0.0 | 28.0 | 100.0 |
| 96 | 0.0 | 50.0 | 100.0 |
| 128 | 0.0 | 62.5 | 100.0 |
| 256 | 0.0 | 93.5 | 100.0 |

### Toy decoder: work to find the allowed tokens (S)

| Mask | Character steps per token | Against a scan |
|---|---|---|
| scan | 155.1 | 1.00 |
| trie | 105.0 | 0.68 |
| cached trie | 3.5 | 0.02 |
| check first, scan if refused, 0% accepted | 156.1 | 1.01 |
| check first, scan if refused, 50% accepted | 76.0 | 0.49 |
| check first, scan if refused, 90% accepted | 16.9 | 0.11 |
| check first, scan if refused, 99% accepted | 2.9 | 0.02 |

### Toy example: masking changes the odds (S)

| Reply | Token masking | The model, given a valid reply |
|---|---|---|
| ax | 0.556 | 0.111 |
| b | 0.444 | 0.889 |

### The twelve predictions

| # | Prediction | Outcome | Seen |
|---|---|---|---|
| 1 | Asked, no constraint: at most half fit the schema as they are | held | fit (%): 0 to 0 (predicted 0 to 50) |
| 2 | Asked, no constraint: at least 80% parse once a code fence is removed | held | parse (%): 100 to 100 (predicted 80 to 100) |
| 3 | Schema: every reply fits, asked or not | held | asked, fit (%): 100 to 100 (predicted 100 to 100); unasked, fit (%): 100 to 100 (predicted 100 to 100) |
| 4 | Any JSON, not asked: at least 95% parse and at most 10% fit the schema | held | parse (%): 100 to 100 (predicted 95 to 100); fit (%): 0 to 0 (predicted 0 to 10) |
| 5 | Not asked, no constraint: no reply parses | held | parse (%): 0 to 0 (predicted 0 to 0) |
| 6 | Asked: correct replies under the schema within 10 points of no constraint | held | difference (points): 0 to 0 (predicted -10 to 10) |
| 7 | Under the schema, asking adds at least 10 points of correct replies | held | difference (points): 11.7 to 11.7 (predicted at least 10) |
| 8 | A grammar allowing any text: same text, at most 5% more time per token | held | time per token, ratio: 0.999 (predicted 0 to 1.05); same text: yes |
| 9 | Dictated letters: 1 to 10 ms more for each forced token | held | ms: 9.01 (predicted 1 to 10) |
| 10 | Records under a schema: at least 0.9 of the unconstrained speed | held | speed ratio: 0.979 (predicted at least 0.9) |
| 11 | Toy: the cached mask needs at most a fifth of a full scan's steps | held | cached / scan: 0.0226 (predicted 0 to 0.2) |
| 12 | Toy, 64 tokens: plain mask completes under half, budget-aware all | held | plain, complete (%): 28 (predicted 0 to 49.9); budget-aware (%): 100 (predicted 100 to 100) |

What this shows:

- **When the prompt asked for JSON, the schema changed nothing the model wrote.** All 60 replies were
  valid JSON inside a code fence, so none parsed as they were and all parsed without it. Under the
  schema all 60 parsed, yet not one token was forced. The server's grammar for a response format also
  accepts a fenced object, and the server takes the fence off before replying
  (`common/chat-auto-parser-generator.cpp`, line 122). The gain came from that clean-up, not from
  masking. With a plain grammar that has no room for a fence, exactly one token per reply was forced
  and the replies were 2,549 tokens in total instead of 2,789.
- **When the prompt did not ask, the schema did the work.** Replies that fit went from 0 to 60 of 60,
  with 16.5% of tokens forced. "Any JSON" made all 60 parse and none fit: the model invented its own
  keys, which is what a format without a schema permits.
- **Valid is not right.** Fully correct replies stayed at 33 of 60 with and without the schema. Nearly
  all the errors are one fact: asked, the model said `resolved` is false in every reply, and unasked
  under the schema it said true in every reply. The grammar guarantees a boolean, not the right one.
- **Prediction 7 held by accident.** Asking gave 33 correct replies against 26, 11.7 points. But 26 of
  the 60 reports are resolved and 34 are not, so a constant "false" beats a constant "true" on this
  set. With more resolved reports the sign would flip. The other four facts were equally right.
- **Checking was too cheap to see.** The grammar that allows any text gave the same text at 157.7
  tokens/s against 157.5 without a grammar.
- **A full mask costs more than the token itself.** With 96.6% of tokens forced, speed
  fell to 0.42 of normal (66.4 against 157.5 tokens/s): 9.01 ms for each forced token, when a whole
  token normally takes about 6.3 ms.
- **A schema on a list of records cost 2%** (155.5 against 158.9 tokens/s), because only 1.2% of its
  tokens were forced. The cost follows how often the model disagrees with the grammar.
- **In the toy, a mask does not guarantee a finished reply.** With 64 tokens to spend, 28% of plainly
  masked replies were complete. Refusing any token after which the shortest ending no longer fits
  made it 100% at every budget, down to the smallest possible one, 53 tokens.
- **In the toy, remembering masks saved nearly all the work**: 3.5 character steps a token against
  155.1 for a scan and 105.0 for a prefix tree.
- **Masking changes the odds.** Drawing first and masking on refusal gives exactly the masked
  distribution, step by step (a test checks this). But that is not the model's own distribution over
  valid replies: in the two-reply example, masking picks `ax` 0.556 of the time, where the model given
  a valid reply would pick it 0.111 of the time.

## What failed or surprised me

- **The zero in the forced column.** Fences vanished from the replies while no token was forced. That
  contradiction is what led to the server's source and to the follow-up.
- **Streamed log probabilities do not add up under a response format.** The stream held some tokens
  back without an entry for them, so forced tokens are counted from plain responses, and decode speed
  uses the server's own timer. Client and server rates differ by at most 1.2%. This was found in a
  smoke test and settled before any measurement.
- **The machine slowed in the validity phase.** 6 of its 18 steps ended with a slow decode probe. That
  phase rested only 5 s between steps, because no timing from it is used. The replies were the same,
  character for character, in all three processes.
- **My reports were badly designed for one fact.** A model that gives a constant answer scores 34 or
  26 of 60 on `resolved`, so that column says nothing about reading.
- **The first version of the toy study was needlessly slow** and recomputed the same sums. Remembering
  them gave a byte-identical results file.

## Not claimed

- **Why a full mask takes 9 ms.** The grammar's work and the second pass over the vocabulary were not
  separated. The two other conditions with forced tokens give 8.57 and 11.24 ms, but they rest on
  small differences and few forced tokens.
- **Why the first text arrives later under some grammars** (107 or 108 against 93 ms, and 57 against
  37 ms). Under a response format the stream may also hold the first tokens back.
- **That constraints never change accuracy.** On one easy task, for one model, they did not when the
  prompt asked for JSON.
- **That the toy's work figures carry over** to a real vocabulary. It has 123 tokens and a
  model of random logits. Character steps are not time.

## Limits

- One small model, one schema of five flat fields, one language, greedy decoding, one stream. A
  harder schema, sampling or several streams at once could behave differently.
- The 60 replies are 60 different reports, not 60 samples of one. Three identical processes show that
  the result repeats, not that it holds for other reports.
- The forced-token pass ran once. For the extraction replies under the schema, the follow-up counted
  the same zero in three processes.
- The toy grammar covers a small part of JSON Schema and refuses the rest.

## Evidence ledger entries

The rows added to [EVIDENCE.md](../../EVIDENCE.md) today: schema validity with and without asking
(M), the code fence (M), correctness (M), the speed costs (M), the toy decoder (S), the twelve
predictions, and two rows of built things.
