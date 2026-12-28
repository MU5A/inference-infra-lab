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
