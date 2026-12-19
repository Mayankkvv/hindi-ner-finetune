---
language:
- hi
license: cc0-1.0
pretty_name: Hindi NER (naamapadam), cleaned subset with JSON targets
size_categories:
- 10K<n<100K
task_categories:
- token-classification
- text-generation
source_datasets:
- ai4bharat/naamapadam
tags:
- ner
- hindi
- label-noise
- data-cleaning
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: validation.jsonl
- config_name: unfiltered_ablation
  data_files:
  - split: train
    path: train_unfiltered.jsonl
---

# Hindi NER (naamapadam), cleaned subset with JSON targets

A processed subset of the **Hindi (`hi`) config of [ai4bharat/naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam)**
(CC0). It was built for fine-tuning a small language model to extract PER / ORG / LOC entities from Hindi
sentences as JSON. The source labels are machine-generated (an English NER model labelled the English side of a
parallel corpus and the labels were projected through word alignment), so they are noisy. This repo documents what
was done about that. All code: https://github.com/Mayankkvv/hindi-ner-finetune

**The human-labelled test split is NOT included.** It was used only to exclude overlapping sentences.
No test label was read while building this data.

## Files

| File / config | Use | Rows |
|---|---|---:|
| `train.jsonl` (config `default`, split `train`) | Main training set: leak-free, deduplicated, quality-filtered, honorifics fixed | 30,000 |
| `validation.jsonl` (config `default`, split `validation`) | Checkpoint selection: leak-free, same cleaning as train | 1,000 |
| `train_unfiltered.jsonl` (config `unfiltered_ablation`) | Ablation: same size as `train`, only leak, duplicate and empty-row rules | 30,000 |

## Columns

| Column | Meaning |
|---|---|
| `id` | Row index in the raw naamapadam `hi` split the row came from |
| `sentence` | Cleaned tokens joined with single spaces |
| `target` | The exact JSON string the model should output: `{"entities": [{"text": ..., "type": ...}]}` |
| `n_entities` | Number of entities in `target` |
| `honorific_fixed` | True if a leading honorific was retagged as O in this row |
| `tokens`, `tags` | Cleaned tokens and the final BIO tags that `target` was decoded from |

Example (first training row with two or more entities):

- sentence: `वाणिज्य और उद्योग मंत्री श्री पीयूष गोयल ने कहा कि यह एक वास्तविक एकल खिड़की प्रणाली होगी और इसके तहत सभी संबंधित राज्य सरकारों और केंद्रीय मंत्रालयों को बोर्ड में लिया जा रहा है ।`
- target: `{"entities": [{"text": "पीयूष गोयल", "type": "PER"}, {"text": "केंद्रीय मंत्रालयों", "type": "ORG"}]}`

Entity text is the entity's tokens joined by single spaces, so it is always a substring of `sentence`. An entity
that appears twice in a sentence is listed twice. A sentence without entities has the target `{"entities": []}`.

## How it was built

Raw `hi` sizes: train 985,787 rows, validation 13,460, test 867.

**Token cleaning (all splits):** remove four invisible characters (U+200E, U+200F, U+2061, U+202A), normalise to
Unicode NFC, strip edge whitespace, drop tokens that become empty. BIO decoding is lenient: an `I-X` that does not
continue an entity of type X starts a new entity.

**Step 1: pool rules (leak control and duplicates), training split.** The first matching rule gets the credit.

| Rule | What it does | Rows removed |
|---|---|---:|
| P1_empty_row | Row has no tokens after cleaning. | 0 |
| P2_test_exact | Sentence is identical to a test sentence (leak). | 20 |
| P3_test_normalised | Sentence matches a test sentence after normalisation, but not exactly (near-duplicate leak). | 61 |
| P4_duplicate | Exact repeat of an earlier sentence in the same split (first copy kept). | 22,605 |

16 distinct train sentences are test sentences. "Normalised" means NFC, keeping only
letters and combining marks, casefolded, so spacing, digits and punctuation differences cannot hide a leak.
Pool size: 963,101 rows.

**Step 2: quality rules, training split.** The rules were chosen from train-only statistics and from manually
reading 8 examples per detector. None was tuned on test labels. "Flagged alone" counts every row a rule hits;
"removed" credits only the first rule that fires, so the removed column adds up.

| Rule | What it does | Rows removed | Rows flagged alone |
|---|---|---:|---:|
| Q1_broken_bio | An I- tag that does not continue an entity of the same type. | 3,732 | 3,732 |
| Q2_adjacent_same_type | Two entities of the same type directly next to each other. | 31,215 | 32,592 |
| Q3_start_function_or_punct_nonPER | ORG/LOC entity starts with a function word or punctuation. | 3,185 | 6,779 |
| Q4_start_honorific_nonPER | ORG/LOC entity starts with an honorific (except 'श्री लंका' = Sri Lanka). | 730 | 821 |
| Q5_start_punct_PER | PER entity starts with punctuation. | 275 | 537 |
| Q6_end_function_punct_or_honorific | Entity ends with a function word, punctuation or an honorific. | 10,451 | 24,425 |
| Q7_no_letters | Entity text contains no letters (digits or punctuation only). | 196 | 717 |
| Q8_minority_type | Entity string whose type disagrees with a >=90% majority seen >=30 times in train. | 11,842 | 13,218 |
| Q9_missed_entity | O-tagged token that is inside an entity >=97% of its >=100 train occurrences. | 2,077 | 2,546 |
| Q10_non_hindi_sentence | Fewer than half of the tokens contain a Devanagari character. | 8,552 | 9,140 |
| Q11_violation_after_honorific_fix | Honorific fix left a rule violation. | 6 | 0 |

Pool 963,101 -> kept 890,840 (72,261 removed, 7.50%).
Q11 is only checked after the honorific fix, so it has no independent count. Very long entities (6+ tokens) were
deliberately kept: in the manual reading they were mixed, and removing them would teach a model that long names
do not exist.

**Step 3: honorific fix.** A leading honorific (and a following ".") inside a PER entity is retagged O. In the
raw train labels 72.9% of PER entities already keep the honorific outside the name, so the minority convention is
normalised to the majority one. 11,839 pool rows (12,017 entities) were changed.

**Step 4: sampling.** A uniform random sample (reservoir sampling, seed 0) of 30,000 rows from the
clean pool for `train`, and of the same size from the pool before the quality rules for `train_unfiltered`. The size
is set by free-GPU time (about 40 minutes per epoch on a T4), not by data availability.

**Validation.** 13,460 raw rows. Rules (same order, first match credited):

| Rule | What it does | Rows removed |
|---|---|---:|
| P1_empty_row | Row has no tokens after cleaning. | 0 |
| P2_test_exact | Sentence is identical to a test sentence (leak). | 357 |
| P3_test_normalised | Sentence matches a test sentence after normalisation, but not exactly (near-duplicate leak). | 7 |
| P4_duplicate | Exact repeat of an earlier sentence in the same split (first copy kept). | 5 |
| V5_in_train | VALIDATION only: sentence also occurs in the raw train split. | 543 |

The quality rules and honorific fix were then applied to the remaining rows, leaving 11,608;
1,000 were sampled with seed 0. 357 distinct validation sentences were test
sentences and were removed.

## Sizes of the published files

| File | Rows | PER | ORG | LOC | Entities / row | Rows without entities | Rows with honorific fix |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train.jsonl` | 30,000 | 21,466 | 19,017 | 20,806 | 2.043 | 10.7% | 382 |
| `train_unfiltered.jsonl` | 30,000 | 23,302 | 20,998 | 21,879 | 2.206 | 9.6% | 0 |
| `validation.jsonl` | 1,000 | 760 | 614 | 765 | 2.139 | 11.6% | 7 |

## Checks run on the written data

All of these are zero, and were re-run on the files downloaded back from the Hub (see
`outputs/hub_dataset_verification.json` in the code repo):
duplicate sentences inside each file, exact overlap with test, normalised overlap with test, and exact overlap
between validation and each training file. Every `target` parses with the project scorer and its entity count
matches `n_entities`. Normalised near-duplicates between validation and the training files: 3 (`train`) and 2 (`train_unfiltered`); they were not removed.

## Known limitations

- **Most label noise is not removed.** The rules flag only about 10% of raw rows, but on the 357 validation
  sentences that also occur in the human-labelled test split, 44% had at least one differing label (and the
  machine labels scored F1 0.77 against the human labels there). Treat these labels as noisy.
- **The filtered set has fewer entities per row** (2.043 against 2.206 unfiltered) because
  most rules need an entity to fire. A comparison of the two training files measures filtering together with this shift.
- Countries and states used as governments flip between LOC and ORG. Case markers can still be absorbed into
  entities where the word lists did not catch them. Press-release headlines run into the first sentence.
- The source dataset card lists a test size of 437; the actual `hi` test file has 867 rows (3 of them empty).

## Reproduce
git clone https://github.com/Mayankkvv/hindi-ner-finetune
python -m src.build_dataset --n-train 30000 --n-val 1000 --seed 0

## Citation

Source data: Mhaske et al., "Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages", ACL 2023
(ai4bharat/naamapadam, CC0).
Licence note: the source dataset card says CC0, but the source's loading script header says CC BY-NC 4.0. I kept CC0 following the card and the assessment brief; check the original terms before reusing this data beyond this assessment.