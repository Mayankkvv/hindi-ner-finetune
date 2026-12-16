# Hindi NER with a Small Open LLM (JSON output)

Take-home assessment: AI Research Intern (Models, Data & Evals).
Fine-tune a small open model (<2B params) to extract PER / ORG / LOC entities
from Hindi sentences as JSON, starting from noisy machine-labelled data
(`ai4bharat/naamapadam`, config `hi`).

**Resume:** [PASTE YOUR RESUME LINK HERE](https://example.com)

**Status:** work in progress

## 1. Results (keep _TBD_ for the table itself):
### Evaluation protocol (`src/score.py`, covered by `tests/test_score.py`)
- **Valid output:** a JSON object with exactly the key `entities`, a list of objects with exactly `text`
  (non-empty string) and `type` (PER/ORG/LOC). Text around the JSON, markdown fences or extra keys = invalid.
- **Invalid outputs** count as "no entities predicted" for that row (gold entities become misses, so
  recall drops and precision is unaffected). The share of invalid outputs is reported with every run.
- **Matching:** same type AND same text after Unicode NFC + strip + whitespace collapsing
  (case-sensitive). A "strict" score without normalisation is reported alongside.
- **Duplicates:** count-aware. Each gold entity can be matched once, so a gold entity occurring twice in
  a sentence must be predicted twice (39 of 864 non-empty test rows contain a repeated entity).
- **Overall** = micro average (pooled counts over PER/ORG/LOC); macro average reported too.
  Zero denominators give 0.0. All 867 test rows are scored, including the 3 empty ones.
- **Variance:** bootstrap over test rows (2,000 resamples, seed 0, percentile 95% intervals).
  Baseline vs fine-tuned uses a paired bootstrap on identical resamples.

## 2. Data decisions

### Entity definition (implemented in `src/ner_utils.py`, covered by `tests/test_ner_utils.py`)
1. **Token cleaning:** remove U+200E, U+200F, U+2061, U+202A (the only invisible characters found in raw data),
   normalise to Unicode NFC, and strip edge whitespace. NFC only rewrites canonically equivalent text. It changes
   940 of 22.0M train tokens (908 rows) and 26 val tokens, and **0 test tokens**, so the test gold is identical to
   the raw data. ZWNJ/ZWJ are kept (legitimate in Devanagari). Tokens that become empty are dropped together with
   their tags. Applied identically to train, val and test.
2. **Sentence text** = cleaned tokens joined by a single space.
3. **Entity text** = the entity's tokens joined by a single space (always a substring of the sentence).
4. **BIO decoding (lenient):** an `I-X` continues the current entity only if that entity has type X,
   otherwise it starts a new entity of type X. (The raw data has broken sequences even in the
   human-labelled test set: train 0.39% of rows, val 0.42%, test 0.81%.)
5. **Empty rows** (3 in test: rows 156, 272, 331) keep their position and output `{"entities": []}`.
6. **JSON format:** `json.dumps(obj, ensure_ascii=False)`, key order `text`, `type`.
7. **Scoring duplicates:** count-aware matching (to be implemented in the scorer).

_More decisions are added as the cleaning rules are built._

## 3. What did not work
_TBD (see EXPERIMENT_LOG.md)_

## 4. Next steps (one more week / bigger GPU)
_TBD_

## 5. Resources used
See [RESOURCES.md](RESOURCES.md).

## 6. How to reproduce
_TBD_