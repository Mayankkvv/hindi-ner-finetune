# Experiment log

Newest entries at the bottom. For each entry: what I tried, what happened, what I decided.

## Setup
- Assessment received: 2026-12-15 07:36 pm 
- Deadline (5 days later): 2026-12-20
- Repo created, virtual environment set up.


## Step 2: Raw data download and dataset-card check
- Downloaded hi_IndicNER_v1.0.zip directly via huggingface_hub, pinned to the repo commit in
  outputs/data_source.json (load_dataset() not used: repo uses a loading script).
- Row counts found: train = 985,787, val = 13,460, test = 867 (card says test = 437, PDF says 867).
- Raw keys found: words, ner (card says words/ner; loading script renames to tokens/ner_tags).
- RESOLVED in Step 3: the raw files store tags as STRINGS (e.g. 'B-PER'), not integers, so
  the card's integer example and the loading script's ClassLabel order are irrelevant when
  reading the raw files directly. My earlier worry about an ORG/LOC swap was wrong.
- Licence conflict: card says CC0, loading script says CC BY-NC 4.0.


## Step 3: Raw data inspection
- First attempt of inspect_data.py crashed: it assumed integer tags. Peeking at raw rows
  (src/peek_raw.py) showed string tags and keys words/ner. Rewrote the script.
- Rows read: train 985,787 / val 13,460 / test 867. Train and val match the card exactly;
  test = 867 (PDF agrees), the card's table says 437, so the card is out of date.
- Structurally rejected: train 0, val 0, test 3 (empty words/ner lists). These 3 rows must stay
  in place: predictions.jsonl needs one line per test row (867), in order.
- Entities (count of B- tags): train PER 767,003 / ORG 686,388 / LOC 731,183;
  val 10,549 / 9,735 / 10,209; test 788 / 521 / 613. About 2.2 entities per sentence in both
  train and test.
- Rows with at least one entity: train 90.4%, val 90.4%, test 86.0% (743 of 864 valid rows).
- Orphan I- tags (an I-X not preceded by B-X or I-X): train 3,825 rows (0.39%, 5,513 tokens),
  val 56 rows (0.42%), test 7 rows (0.81%). Even the human-labelled test set has some, so
  entity extraction from gold needs an explicit rule.
- Whitespace inside tokens: train 0, val 0, test 1 row (2 tokens). OPEN: the raw peek showed a
  wide gap inside one token in the first val AND first test row, but the check flags nothing in
  val. To inspect the actual code points.
- Exact duplicate rows inside a split: train 22,613 (2.29%; 963,174 distinct sentences),
  val 5, test 1 (863 distinct of 864 valid).
- Exact-sentence overlap (distinct sentences): train&val 559, train&test 16, val&test 357.
  357 of 863 distinct test sentences (41.4%) also appear in val; 16 (1.9%) also appear in train.
  The first rows of val and test are identical, labels included. TO CHECK: whether the shared
  val rows carry human labels instead of machine labels.
- Tokens per row: train mean 22.35, median 20, p95 48, max 100; test mean 23.02, p95 49, max 93.
- Hypothesis to quantify: the honorific "श्री" is the most frequent first word of PER entities
  in train but is not in test's top 12, so machine and human labels may differ on whether
  honorifics belong inside a name.

  
## Step 4: Audit of open questions (src/audit_open_questions.py -> outputs/data_audit.json)
(Resolves the OPEN / TO CHECK items from Step 3.)
- The "wide gap" in the token for जुर्माना: 8 code points, all Devanagari, no space. It was a
  console display artifact. No fix needed.
- Invisible characters: train 218 tokens (U+200E x234, U+200F x15, U+2061 x3, U+202A x1),
  val 1 token (U+200E), test 0. Plan: strip exactly these four. U+200C/U+200D (ZWNJ/ZWJ) are
  legitimate in Devanagari and none were found.
- Test has 2 tokens with a trailing space (U+0020), both in the row at line index 224.
  Scorer and sentence builder must strip token edges.
- Empty test rows: line indices 156, 272, 331 (0-based). They always get {"entities": []}
  and stay in predictions.jsonl (867 lines).
- Repeated sentences inside a split: train 22,613, val 5, test 1. Conflicting labels among
  them: 0 in every split. Dropping exact duplicates is safe.
- Label agreement on shared sentences: train&val 559 shared, 559 identical (0 differ);
  val&test 357 shared, 200 identical, 157 differ (44.0%, strict sentence-level count);
  train&test 16 shared, 7 identical, 9 differ (too small to interpret).
  Machine labels (val) are therefore not copies of the human test labels.
- Honorifics in train (tag on the honorific token itself): श्री n=56,928: O 70.9%, B-PER 23.3%;
  श्रीमती n=3,541: O 42.9%, B-PER 49.8%; डॉ n=11,435: O 95.1%, B-PER 0.7%.
  The machine labels are inconsistent about whether an honorific is part of a name.
  Share of PER entities that start with an honorific: train 2.0%, val 1.9%, test 0.4% (3 of 788).
  Test has too few cases (श्री n=19) to base a rule on.
- Principle for the report: I looked at test statistics for auditing and leak checks only.
  Cleaning rules are justified by train/val evidence (and the annotation guidelines), never by
  the effect on test scores.


  
## Step 5: Shared entity rules and the cleaned gold test file
- Wrote src/ner_utils.py (token cleaning, lenient BIO decoding, JSON target) and
  tests/test_ner_utils.py: 13 unit tests, all passing.
- Test file: 867 raw lines = 867 parsed rows (no blank lines, so row index = line index).
  Empty rows 156, 272, 331 decode to {"entities": []}.
- Rows with at least one entity: 743 (matches Step 3).
- Decoded gold entities: PER 790, ORG 525, LOC 614 = 1,929, against 1,922 B- tags. The 7 extra
  come from the 7 orphan I- tags (PER +2, ORG +4, LOC +1), matching the 7 orphan tokens counted
  in Step 3.
- Tokens dropped by cleaning in test: 0. Entities whose text is not a substring of the
  sentence: 0.
- 39 rows contain the same (text, type) gold entity more than once. Decision for the scorer:
  count-aware (multiset) matching, each gold entity matched at most once.
- The Windows console draws gaps inside some Hindi words and even inside English words
  next to Devanagari. The substring check above proves the data itself is clean.

  
## Step 6: Scorer (src/score.py, tests/test_score.py, src/sanity_check_scorer.py)
- Built the scorer before any model run, so baseline and fine-tuned model use identical rules
  (rules are written in the README under "Evaluation protocol").
- Rules: strict JSON validity; invalid output = no entities for that row (recall pays, precision
  unaffected); match = same type + same text after NFC/strip/whitespace-collapse; count-aware
  duplicates; micro overall plus macro; percentile bootstrap CIs (2,000 resamples, seed 0);
  paired bootstrap for baseline vs fine-tuned.
- Unit tests: 37 passing in total (13 for ner_utils, 24 for the scorer).
- Sanity check on the real gold file with fake predictions of known score:
  perfect F1 1.0000 (CI [1.0, 1.0]); empty predictions F1 0.0000; garbage = 867 invalid, F1 0.0000;
  half garbage = 433 invalid, P 1.0000, R 0.5132, F1 0.6783; relabelling every PER as ORG
  gives F1 0.5905 (= 1,139 / 1,929 by hand), ORG precision 0.3992, PER recall 0.0000, and
  type-ignoring F1 1.0000.
- Slip in my own work worth recording: the first version of score_run contained a tangled
  expression for the type-ignoring diagnostic; it was replaced by a helper (untyped_overall)
  before any numbers were produced. Tests and sanity checks were run on the corrected file only.

  
## Step 7: Candidate models and Hindi tokenizer efficiency (src/model_candidates.py -> outputs/model_candidates.json)
- Measured on a fixed random sample of 2,000 TRAIN sentences (seed 0, mean 22.2 words);
  the test split was not used for model selection.
- Tokens per Hindi sentence (mean / p95), tokens per word, chars per token, answer-JSON tokens:
  Gemma-3-1b-it 28.3 / 61, 1.28, 3.87, 36.3 | Qwen3.5-0.8B 46.2 / 99, 2.08, 2.37, 41.9 |
  Qwen2.5-1.5B-Instruct 99.6 / 212, 4.49, 1.10, 52.1 | Qwen3-1.7B identical to Qwen2.5 (same tokenizer).
- Sentence + answer tokens per example: Gemma 64.6, Qwen3.5 88.1, Qwen2.5 151.7 (2.35x Gemma).
  Answer tokens (generated one at a time): Gemma 36.3, Qwen2.5 52.1 (1.44x).
- Hub total parameters: Qwen2.5-1.5B 1.544B, Qwen3-1.7B 2.032B (model card says 1.7B), Qwen3.5-0.8B
  0.873B, Gemma-3-1b-it 1.000B, Llama-3.2-1B-Instruct 1.236B. Qwen3-1.7B dropped: the card says 1.7B but the
  Hub count exceeds 2B, and its tokenizer has no advantage over Qwen2.5.
- Round-trip decode(encode(text)) == text: Gemma 100%, all Qwen tokenizers 99.80% (4 of 2,000).
  Hypothesis (unverified): Qwen tokenizers NFC-normalise. To check on the data in the cleaning step.
- Llama-3.2-1B-Instruct: HTTP 403, licence acceptance not granted at the time of the run. Not measured.
- Gemma 3 precision risk: reported to overflow in float16 on GPUs without bfloat16 (T4); to test on the GPU.
- Local machine has no PyTorch (warning is harmless); training runs on Colab/Kaggle.
- Provisional shortlist for the T4 feasibility probe: Gemma-3-1b-it, Qwen3.5-0.8B, Qwen2.5-1.5B-Instruct.
  Final model decision pending the probe.


## Step 8: Llama added; Unicode normalisation audit (src/check_normalisation.py -> outputs/normalisation_check.json)
- Llama-3.2-1B-Instruct access granted. Hub total 1.236B params, licence llama3.2.
- Final tokenizer table on the same 2,000 train sentences (before the NFC rule): tokens per sentence mean/p95,
  tokens per word, chars per token, answer-JSON tokens, round-trip:
  Gemma 28.3/61, 1.28, 3.87, 36.3, 100% | Qwen3.5-0.8B 46.2/99, 2.08, 2.37, 41.9, 99.80% |
  Llama-3.2-1B 57.6/121, 2.59, 1.91, 43.0, 100% | Qwen2.5-1.5B (= Qwen3) 99.6/212, 4.49, 1.10, 52.1, 99.80%.
- Tokens + answer per example, relative to Gemma (64.6): Qwen3.5 1.36x, Llama 1.56x, Qwen2.5 2.35x.
- Round-trip failures: all 4 of 2,000 for the Qwen tokenizers are exactly the NFC form of the original
  (Llama 0, Gemma 0), so the Qwen tokenizers normalise internally.
- What differs: base letter + nukta sequences that NFC merges (U+0928 U+093C -> U+0929, U+0930 U+093C -> U+0931,
  U+0933 U+093C -> U+0934) and nukta/virama order (U+094D U+093C -> U+093C U+094D). My first guess (precomposed
  U+0958..U+095F) was wrong about which letters, right about the cause. Examples look like a source-text error:
  the nukta of ड़ placed after the following न in words such as छोड़ने, लड़ने, जुड़ने. NFC does not repair it.
- Prevalence (tokens not in NFC): train 940 / 22,029,396 (0.0043%, 908 rows); val 26 / 304,282 (0.0085%, 24 rows);
  test 0 / 19,893. Gold test entities not in NFC: 0 of 1,929.
- Decision: NFC-normalise every token in all splits as part of token cleaning (rule 1 in src/ner_utils.py).
  It does not change any test token; verified by an identical SHA-256 of data/processed/test_gold.jsonl before
  and after (hash:07889DA1731A62CCA03D0D44582C2DB28E267E812535BA3BE9991CFE2D8A40EC) and an unchanged outputs/gold_stats.json.
- After the rule: pytest 41 passed; re-run of model_candidates round-trip = 100% for all five tokenizers.
- Model shortlist for the GPU feasibility probe: Llama-3.2-1B-Instruct, Gemma-3-1b-it, Qwen3.5-0.8B.
  Fallback Qwen2.5-1.5B-Instruct. Dropped Qwen3-1.7B (Hub count 2.032B vs card 1.7B, no tokenizer advantage).


## Step 9: GPU feasibility probe on Colab (src/gpu_probe.py -> outputs/gpu_probe_Tesla_T4.json)
- Environment: Colab free, Tesla T4 15.6 GB, compute capability 7.5 (no native bf16), Python 3.13,
  torch 2.14.1+cu130, transformers 5.24.1, peft 0.22.0. Setup: fp16 autocast + GradScaler, LoRA r=16 on all
  linear layers, batch 4, max length 384, 20 steps over 16 TRAIN sentences (the batches repeat, so the
  falling losses are memorisation and say nothing about quality).
- Largest fp16 activation (limit 65,504): Llama 409.5 (0.6%), Qwen3.5 74.7 (0.1%), Qwen2.5 7,476 (11.4%),
  Gemma 61,024 (93.2%).
- Skipped GradScaler steps: Llama 0, Qwen2.5 0, Gemma 2, Qwen3.5 7 (its first 7 losses repeat at steps 4-7
  because no weight update happened; scale 65,536 -> 512). Non-finite losses: 0 for all four.
- Training tokens/s: Llama 1,659.7 | Gemma 1,206.3 | Qwen2.5 1,170.8 | Qwen3.5 832.8.
  Generation tokens/s (batch 8, un-tuned): Llama 235.0 | Gemma 109.3 | Qwen2.5 102.8 | Qwen3.5 63.1.
  Peak training memory (GB): Llama 7.32 | Gemma 7.73 | Qwen2.5 11.16 | Qwen3.5 11.89.
- Qwen3.5 fell back to slow reference code for the linear-attention layers (causal_conv1d and
  flash-linear-attention not installed). Installing them is untested.
- Estimated examples/s in training (train tokens/s divided by Step-7 tokens per example plus an assumed
  30 prompt tokens): Llama ~12.7, Gemma ~12.8, Qwen3.5 ~7.1, Qwen2.5 ~6.4. Seconds per generated answer:
  Llama 0.18, Gemma 0.33, Qwen2.5 0.51, Qwen3.5 0.66.
- Un-tuned sample outputs are not baseline results: the probe prompt did not specify the output schema.
- DECISION: base model = meta-llama/Llama-3.2-1B-Instruct, 1,235,814,400 parameters. Reasons: fp16 headroom
  on a T4, fastest training and generation, 100% round-trip, 1.7x fewer tokens than Qwen2.5, Hindi listed
  on the card, instruct variant allows a fair prompted baseline.
- Rejected: Gemma-3-1b-it (93% of the fp16 limit, 2x slower generation), Qwen3.5-0.8B (slow fallback
  kernels, 7 skipped steps, 11.9 GB), Qwen2.5-1.5B-Instruct (2.35x tokens per example, 11.2 GB),
  Qwen3-1.7B (2.032B on the Hub, same tokenizer as Qwen2.5).
- Licence obligations (Llama 3.2 Community License): "Built with Llama" on the README and model card; a copy
  of the licence and a NOTICE file with the attribution sentence in the published adapter repo; the
  published model name must begin with "Llama".
- Estimated cost of one epoch: 10k rows ~13 min, 20k ~26 min, 40k ~52 min, 50k ~66 min (from a 20-step probe).


## Step 10: Baseline, Part 1 (src/prompts.py, src/make_fewshot.py, src/baseline.py -> outputs/baseline/)
- Protocol fixed before any run: two prompt variants with identical instructions (zero-shot; few-shot with
  6 TRAIN examples), chosen on a 200-sentence VALIDATION dev set (validation rows that also occur in test
  removed), rule: highest F1, then fewer invalid outputs, then few-shot. The chosen variant ran once on test.
  Llama-3.2-1B-Instruct, chat template, greedy decoding, fp16, batch 8, max 256 new tokens, prompt v1.
  The 3 empty test rows are not sent to the model ({"entities": []} by rule, same rule for later models).
- Few-shot examples: chosen by rule from the seed-0 train sample (8-25 tokens, well-formed BIO, 2-4 entities
  with two or more types, not in test, plus one example with no entities); the list is in
  outputs/fewshot_examples.json. Hand-reviewed before use: (keep this only if you really read all six).
- Chosen variant: few_shot (dev scores of both variants and timings are in outputs/baseline/run_info.json).
- OFFICIAL BASELINE on all 867 test rows (strict JSON rule, NFC-normalised matching, count-aware):
  overall P 0.5077 / R 0.4977 / F1 0.5026 [0.4739, 0.5302]; PER F1 0.6031 [0.5568, 0.6501];
  ORG F1 0.3856 [0.3446, 0.4276]; LOC F1 0.4925 [0.4356, 0.5456]; macro F1 0.4937.
- Invalid outputs: 48 of 867 (5.54%): 16 not JSON, 32 with an entity type outside PER/ORG/LOC. A row with
  one bad type is invalid as a whole.
- Lenient diagnostic (first JSON object cut out of the raw text): 1 row rewritten (whitespace only),
  scores identical to the digit, so formatting chatter around the JSON is not the cause of the invalid rows.
- Type-ignoring F1 0.5435 vs typed 0.5026: type confusion costs about 4 points; the rest is missed,
  invented or differently-bounded spans. Predicted 1,891 entities (gold 1,929); 69 of them (3.6%) do not occur
  in their sentence (the model altered the copied text).
- Weak spot: ORG precision 0.3376; LOC recall 0.4267.
- The CI half-width of about 2.8 F1 points reflects only 867 test sentences. The gain claim will rest on the
  paired bootstrap of the difference.

  
## Step 10 (addendum): dev scores, failure inspection, cost (src/inspect_baseline.py)
- Dev set (200 validation sentences, 357 validation rows that also occur in test removed), F1 / invalid share /
  outputs hitting the 256-token limit: zero_shot 0.2529 / 22.0% / 13; few_shot 0.4191 / 4.0% / 1.
  The rule fixed in advance chose few_shot. Dev and test F1 are not comparable (different sentences; dev gold is
  machine-labelled, test gold is human).
- Test invalid outputs (48): 16 not_json, 32 bad_entity_type. 15 outputs hit the 256-token limit, so almost all
  not_json rows are degenerate repetition loops cut off mid-JSON (e.g. row 165); row 317 is broken syntax.
- Types the model invented in the 32 bad-type rows: NUM 21, ADJ 9, DATE 8, VERB 4, PRP 3, TIME 2, CONJ 1,
  NATURAL 1, MONTH 1, PRONOUN 1 (51 uses): it tags numbers, adjectives and verbs as if doing general tagging.
- Examples of wrong entities seen in the printed rows: a common noun as PER (row 108), an economic term as LOC
  (row 99), generic words as ORG (row 221), a chip model number as PER (row 94).
- 69 predicted entities are not in their sentence; I did not look at the source sentences, so whether these
  are spelling or inflection changes, merged words or invented text is NOT established. To check in the fine-tuned
  model's error analysis.
- Cost (Part 4 item 6): mean tokens per Hindi test sentence with the Llama tokenizer 59.48 (median 53, p95 124.7,
  864 non-empty rows, no special tokens). Baseline generation time 365.2 s for 864 sentences on a Colab T4
  (few-shot prompt, batch 8, 15 looping outputs ran to the 256-token limit); peak GPU memory 3.31 GB.
  Not the fine-tuned model's inference time.
- Baseline run environment: Tesla T4, torch 2.14.1+cu130, transformers 5.24.1 (full details in run_info.json).



## Step 11: Label-error analysis on TRAIN (src/analyze_noise.py -> outputs/noise_analysis.json, outputs/noise_examples.md)
- Train: 985,787 rows, 2,190,087 entities (2.2 per sentence), 441,438 distinct entity strings.
- Rows flagged by each detector (share of rows): 1 broken BIO 3,825 (0.39%; matches Step 3) | 2 adjacent same-type
  entities 33,544 (3.40%) | 3 entity starts with function word/punctuation 11,053 (1.12%) | 4 entity ends with one
  23,422 (2.38%) | 5 entity without letters 743 (0.08%) | 6 entity of 6+ tokens 40,386 (4.10%) |
  7 minority type for an entity string with >=30 train occurrences and >=90% majority 13,566 (1.38%) |
  8 O-tagged token that is an entity >=97% of its >=100 occurrences 2,582 (0.26%) | 9 sentence with <50% Devanagari
  tokens 9,704 (0.98%).
- Union: 100,889 rows (10.23%) flagged by at least one detector; 884,898 rows flagged by none.
- Honorific convention in PER entities: 41,194 PER entities have the honorific outside the entity (tagged O),
  15,317 have it inside (72.9% vs 27.1%). Majority convention = honorific outside the name.
- AUDIT ONLY (no rule tuned on it): on the 357 validation sentences that also occur in test, machine labels scored
  against human labels: overall P 0.7595 / R 0.7824 / F1 0.7708; PER 0.7859, ORG 0.6967, LOC 0.8259 (F1);
  identical entity lists in 56.3% of sentences. ORG is the noisiest type. Rough reference only: the 357 sentences
  are not a random sample and a model can partly average out label noise.
- Most of the noise is not detectable by rules: about 10% of train rows are flagged, but 43.7% of the audited
  sentences differ from the human labels.
- My reading of the examples (R = mostly real errors, M = mixed, F = mostly fine): 1:R 2:R 3:R 4:R 5:R
  6:M 7:R 8:R 9:M.

  ## Step 12: Training/validation set build (src/dataset_rules.py, src/build_dataset.py -> outputs/dataset_stats.json, outputs/dataset_rules.md)
- Leak checks use test SENTENCES only (863 distinct, 861 after normalisation); no test label is read.
  Normalisation = NFC, keep letters and combining marks, casefold.
- TRAIN: 985,787 rows read. Pool rules (first match): empty 0 | exact test overlap 20 rows (16 distinct sentences) |
  normalised-only test overlap 61 | duplicates 22,605 -> pool 963,101.
- TRAIN quality rules (removed by first match / flagged alone): Q1 broken BIO 3,732/3,732 | Q2 adjacent same type
  31,215/32,592 | Q3 non-PER starts with function word or punctuation 3,185/6,779 | Q4 non-PER starts with honorific
  730/821 | Q5 PER starts with punctuation 275/537 | Q6 ends with function word, punctuation or honorific
  10,451/24,425 | Q7 no letters 196/717 | Q8 minority type 11,842/13,218 | Q9 missed entity 2,077/2,546 |
  Q10 non-Hindi 8,552/9,140 | Q11 violation after honorific fix 6. Pool 963,101 -> 890,840 kept (7.50% removed).
- Honorific fix (retag a leading honorific and a following "." as O in PER entities; justified by the 72.9%
  majority convention in train): 11,839 rows, 12,017 entities in the pool.
- VALIDATION: 13,460 rows. Removed: 357 test overlap, 7 normalised test overlap, 5 duplicates, 543 also in train
  -> 12,548; quality rules removed 940 -> 11,608; 1,000 sampled (seed 0). Same rules and fix as train.
- Row budget: 30,000 per training set (uniform reservoir sample, seed 0), about 42 min per run on a T4 at about
  12 examples/s. Two sets: train.jsonl (filtered + honorific fix) and train_unfiltered.jsonl (pool rules only).
- Output sizes: train PER/ORG/LOC 21,466/19,017/20,806 (10.7% rows without entities); train_unfiltered
  23,302/20,998/21,879 (9.6%); validation 760/614/765 (11.6%).
- CONFOUND for the ablation: filtered has 2.04 entities per row, unfiltered 2.21, because most rules need an
  entity to fire. The ablation measures filtering together with this shift.
- Verification (re-read written files): 0 duplicates, 0 exact or normalised test overlap, 0 targets the scorer
  cannot parse, 0 exact validation/train overlap. Info: 3 and 2 normalised validation/train overlaps.
- Judgement calls added in this step: "श्री लंका" exempt from Q4; rows that violate a rule after the honorific
  fix are dropped (Q11); duplicates removed before the quality rules.
- Rules are NOT tuned on test. Most noise is invisible to rules (Step 11 audit: 44% of audited sentences differ
  from human labels).

  ## Step 13: Dataset published to the Hub (src/publish_dataset.py -> outputs/dataset_card.md, outputs/hub_dataset_verification.json)
- Dataset repo: https://huggingface.co/datasets/Mayank2803/hindi-ner-naamapadam-clean (public, licence cc0-1.0), commit 79c2a1344cf30d17264b391d3566c50814276140. Files: train.jsonl (30,000), validation.jsonl (1,000),
  train_unfiltered.jsonl (30,000, config unfiltered_ablation). The test split is not uploaded.
- The card is generated from outputs/dataset_stats.json, so its numbers come from the build code.
- After upload the files were downloaded back from the Hub at that commit: bytes identical to the local files;
  0 duplicate sentences; 0 exact and 0 normalised overlap with test; 0 exact validation/train overlap; every
  target parses with the scorer. Info only: 3 (train) and 2 (train_unfiltered) normalised near-duplicates
  against validation, kept.
- Card states the source-card mismatch (test size 437 vs actual 867) and the limits: most noise remains, and the filtered set has fewer entities per row (2.04 vs 2.21).


## Step 14: LoRA fine-tune, main run (src/prompts.py, src/ft_data.py, src/train_lora.py -> outputs/runs/main/)
- Base model meta-llama/Llama-3.2-1B-Instruct. Data: published dataset commit 79c2a1344cf30d17264b391d3566c50814276140, train.jsonl (30,000 rows; 50 dropped for exceeding 512 tokens, 29,950 used), validation.jsonl (1,000 rows). The test split is never read by the training script.
- Prompt ft-v1 (short system prompt, built by build_ft_messages for both training and inference). Loss only on the
  answer tokens plus <|eot_id|>; prompt and answer tokenised separately so the boundary matches inference.
- LoRA r=16, alpha=32, dropout 0.05 on q,k,v,o,gate,up,down. 1 epoch, micro-batch 4 x 8 accumulation = effective 32,
  936 optimizer steps, lr 2e-4 with 5% warmup and cosine decay, weight decay 0.01, grad clip 1.0, seed 0.
- Precision: Tesla T4 (15.6 GB, compute capability 7.5, no bf16): fp16 autocast, fp32 LoRA weights, GradScaler.
  Skipped optimizer steps 0, non-finite losses 0. Peak memory 9.18 GB.
- Validation loss (per answer token, every 100 steps): 0.2147 (step 0) | 0.0852 | 0.0736 | 0.0684 | 0.0664 | 0.0638 |0.0610 | 0.0593 | 0.0580 | 0.0577 (step 900) | 0.0577 (step 936). Best checkpoint chosen on validation loss
  only: step 936.
- GPU time: 3,272.8 s for the train-and-validate loop (448.1 s of it validation) = 54.5 min; about 10.6 training examples/s. Colab session total 59 min.
- Caveats: validation loss is measured against machine labels, and it is not F1, so no accuracy claim is made until the test evaluation. The loss was still falling at the end, so one epoch on 30k rows is under-trained. The last two validation losses are equal because the cosine schedule reached about 0.
- Best adapter pushed to the PRIVATE Hub repo Mayank2803/Llama-3.2-1B-Hindi-NER-LoRA (best_checkpoint/). It becomes public with a model card, licence copy and NOTICE file in the publishing step.


## Step 15: Test predictions for both adapters and the unfiltered ablation (src/predict.py -> outputs/predictions/, outputs/runs/ablation_unfiltered/)
- Evaluation rule set before running: each adapter is evaluated on test ONCE, and nothing (hyperparameters, prompt,
  checkpoint) is changed after seeing a test score. The checkpoint was fixed earlier by validation loss.
- Refactor: the prompt text is built by render_prompt in src/ft_data.py for both training and inference; a unit test
  checks it is identical to the prompt used in training. The main adapter was trained before the refactor; the logic
  is unchanged.
- Predictions generated from the adapters on the Hub (main: Mayank2803/Llama-3.2-1B-Hindi-NER-LoRA/best_checkpoint).
  Greedy, fp16 autocast, batch 16, adapter not merged, 864 sentences sent to the model, 3 empty rows answered by rule.
- Main adapter: 269.9 s over the test split (0.312 s/sentence), peak 3.22 GB, 0 outputs hit the token limit, 0.0% invalid
  by the quick view. Tokens per Hindi test sentence (mean) 59.48, mean answer tokens 45.39.
- Ablation (identical command, seed and validation set; only the training file changed, train_unfiltered):
  934 optimizer steps, 29,867 rows used (133 dropped as longer than 512 tokens), 0 skipped steps, validation loss
  0.2147 -> 0.05967 (best at step 934), 2,959.4 s loop (378.6 s validation), peak 9.36 GB. Inference 277.3 s, 0.0% invalid.
  The validation losses of the two runs are not a quality comparison: the unfiltered run was trained on the raw
  honorific convention while the validation file is cleaned.
- Confounds in the ablation: the filtered set has 2.04 entities per row against 2.21, and the main run dropped far
  fewer rows as too long (about 16-47 against 133), so filtering also shifts the length mix.
- Quick views only (official numbers are scored locally): main F1 0.7974, unfiltered 0.7903, baseline 0.5026.
- Official scores (src/score.py, paired bootstrap): see outputs/scores_finetuned_main.json,
  scores_ablation_unfiltered.json, scores_main_vs_unfiltered.json.


## Step 15 (addendum): Official test scores (src/score.py -> outputs/scores_*.json)
- Scorer settings: normalised matching (NFC, strip, collapse whitespace), count-aware, an invalid output counts as no
  entities, percentile bootstrap 95% CI over test rows with 2,000 resamples (seed 0), paired resamples for differences.
- Fine-tuned main adapter: overall P 0.7678 / R 0.8294 / F1 0.7974 (95% CI 0.7759-0.8176); PER 0.8459, ORG 0.7297,
  LOC 0.7933 (F1). Invalid outputs 0 (0.00%). Strict matching gives the same F1; type-ignoring F1 0.8173. 2,084
  predicted entities (4 not found in their sentence) against 1,929 gold.
- Baseline (few-shot): overall F1 0.5026 (CI 0.4739-0.5302), invalid 5.54%.
- Paired bootstrap, main minus baseline: overall +0.2948 (CI +0.2634 to +0.3256), PER +0.2428, ORG +0.3441,
  LOC +0.3008, all CIs exclude 0; no resample had a difference <= 0. The gain is larger than the noise.
- Ablation, unfiltered (same size, same config): overall F1 0.7903 (CI 0.7668-0.8113), invalid 0.00%.
- Paired bootstrap, main minus unfiltered: overall +0.0071 (CI -0.0049 to +0.0196; 12.0% of resamples <= 0), PER
  +0.0074, ORG +0.0010, LOC +0.0108, every CI includes 0. Conclusion: the effect of filtering is not distinguishable from noise in this test. Caveats: one training seed per condition (bootstrap measures test-sampling noise only);
  confounds are entities per row (2.04 vs 2.21) and length (133 vs about 16-47 rows dropped as too long).
- Cost (main adapter, T4, batch 16, fp16, adapter not merged): 59.48 Llama tokens per Hindi test sentence on average,45.39 answer tokens, 269.9 s for 864 sentences (0.312 s/sentence), peak 3.22 GB.


## Step 16: predictions file and error analysis

- Built `predictions.jsonl` (867 lines) from the main adapter's raw outputs;
  it scores identically to the raw outputs (overall F1 0.7974).
- Classified all 602 error items automatically; counts reconcile with the
  scorer (329 missed, 484 spurious). Largest kind: spurious 45.3%.
- Read a random sample of 40 items by hand: 24 gold right, 9 model right,
  7 ambiguous; automatic kind right in 39/40. Tally is reproducible with
  `python -m src.review_tally` (`outputs/error_review.json`).
- Caveat: one reviewer (me), 40 items, no second opinion. I made one
  judgement call that I rechecked for consistency (generic nouns such as
  "college" are not named entities). Headline scores were not changed.

  ## Step 17: publish the adapter

- Published the main adapter (best validation loss, step 936) to
  Mayank2803/Llama-3.2-1B-Hindi-NER-LoRA at the repo root, with model card,
  NOTICE ("Built with Llama"), and the LICENSE / USE_POLICY.md copied from
  Meta's official repo. Repo name starts with "Llama" as the licence requires.
- Single atomic commit; old best_checkpoint/ folder removed in the same commit.
  Verified by anonymous download and SHA-256 comparison
  (outputs/hub_model_verification.json).
- Ablation adapter left private (not required; its predictions are committed
  and the code/data are public).
- Not yet done: an end-to-end run of the published adapter from a fresh clone
  (planned for the final reproduction check).

  ## Step 18: README report

- Added data decisions, what did not work, next steps, resources and AI-tool
  disclosure, resume link and "Built with Llama" line.
- Filled the remaining blanks (dropped-row count, token figures, ledger).
- Not yet done: exact reproduction commands and a fresh-clone run (Step 19).

## Step 19: reproduction check

- Fresh clone on Windows, CPU only: 89 tests passed; re-scored every committed
  raw output. All printed scores and confidence intervals identical to the
  report. The regenerated score JSON files differ only in the download
  timestamp and in Windows path separators (backslashes).
- First re-run of the ablation score omitted --baseline, so its paired block was
  missing; re-run with the flag matched. README command corrected.
- Colab T4, published adapter Mayank2803/Llama-3.2-1B-Hindi-NER-LoRA, loaded
  fresh from the Hub: overall F1 0.7974, PER 0.8459, ORG 0.7297, LOC 0.7933,
  0% invalid, 270.3 s for 864 sentences, peak 3.22 GB. Identical to committed.
- First Colab attempt failed with 401 on the gated base model because the
  notebook had no HF token; fixed by enabling the secret for the notebook.
- Main run dropped 50 of 30,000 train rows (>512 tokens): 29,950 used, 936 steps.