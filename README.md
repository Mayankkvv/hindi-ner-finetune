# Hindi NER with a Small Open LLM (JSON output)

Take-home assessment: AI Research Intern (Models, Data & Evals).
Fine-tune a small open model (<2B params) to extract PER / ORG / LOC entities
from Hindi sentences as JSON, starting from noisy machine-labelled data
(`ai4bharat/naamapadam`, config `hi`).

**Resume:** https://drive.google.com/file/d/1MvmyGZDnE56LITdewWTkZIn_IjSruN-b/view?usp=drive_link

**Built with Llama.** This project fine-tunes `meta-llama/Llama-3.2-1B-Instruct` under the
Llama 3.2 Community License.

- **Processed dataset:** https://huggingface.co/datasets/Mayank2803/hindi-ner-naamapadam-clean (CC0)
- **Model adapter:** https://huggingface.co/Mayank2803/Llama-3.2-1B-Hindi-NER-LoRA (LoRA on Llama-3.2-1B-Instruct, built with Llama)
- **Predictions:** `predictions.jsonl` (867 lines, one per test row, in test order)

**Status:** complete. Reproduction checked from a fresh clone (CPU re-scoring of all committed outputs) and on a Colab T4 with the published adapter (overall F1 0.7974, identical).

## 1. Results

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


### Baseline: Llama-3.2-1B-Instruct, no fine-tuning (few-shot prompt v1, full test split, 867 rows)

| Type | Precision | Recall | F1 | F1 95% CI (bootstrap, 2,000 resamples) |
|---|---|---|---|---|
| PER | 0.6226 | 0.5848 | 0.6031 | [0.5568, 0.6501] |
| ORG | 0.3376 | 0.4495 | 0.3856 | [0.3446, 0.4276] |
| LOC | 0.5822 | 0.4267 | 0.4925 | [0.4356, 0.5456] |
| **Overall (micro)** | **0.5077** | **0.4977** | **0.5026** | **[0.4739, 0.5302]** |

Invalid outputs: 48 of 867 (5.54%), counted as "no entities" for that row: 16 not JSON, 32 with a type outside
PER/ORG/LOC. Prompt variant chosen on a validation dev set, never on test.

### Test results (867 human-labelled sentences, entity-level, normalised exact match)
| System | PER F1 | ORG F1 | LOC F1 | Overall P | Overall R | Overall F1 (95% CI) | Invalid JSON |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (Llama-3.2-1B-Instruct, 6-shot) | 0.6031 | 0.3856 | 0.4925 | 0.5077 | 0.4977 | 0.5026 (0.4739-0.5302) | 5.54% |
| **Fine-tuned (LoRA, filtered 30k)** | **0.8459** | **0.7297** | **0.7933** | 0.7678 | 0.8294 | **0.7974 (0.7759-0.8176)** | 0.00% |
| Ablation: LoRA, unfiltered 30k | 0.8385 | 0.7287 | 0.7825 | 0.7589 | 0.8243 | 0.7903 (0.7668-0.8113) | 0.00% |

Fine-tuned model, per type (95% bootstrap CI on F1):

| Type | Precision | Recall | F1 | F1 95% CI |
|---|---:|---:|---:|---|
| PER | 0.8092 | 0.8861 | 0.8459 | [0.8144, 0.8751] |
| ORG | 0.6923 | 0.7714 | 0.7297 | [0.6936, 0.7628] |
| LOC | 0.7808 | 0.8062 | 0.7933 | [0.7558, 0.8274] |
| **Overall (micro)** | **0.7678** | **0.8294** | **0.7974** | **[0.7759, 0.8176]** |

Paired bootstrap (2,000 resamples of the test rows, 95% interval of the F1 difference):

| Comparison | PER | ORG | LOC | Overall |
|---|---:|---:|---:|---:|
| Fine-tuned minus baseline | +0.243 (0.195 to 0.293) | +0.344 (0.298 to 0.391) | +0.301 (0.250 to 0.358) | **+0.295 (0.263 to 0.326)** |
| Filtered minus unfiltered | +0.007 (-0.013 to 0.029) | +0.001 (-0.020 to 0.023) | +0.011 (-0.007 to 0.029) | +0.007 (-0.005 to 0.020) |

**The gain from fine-tuning is far larger than the noise. The effect of filtering is not distinguishable from noise.**
The intervals measure test-sampling noise only. Each condition was trained once (seed 0).
The ablation adapter is not published (the code and both datasets are).

Ignoring entity type, the fine-tuned model's overall F1 is 0.8173, so about 2 points of the gap to a perfect
score come from type confusions. It predicts 2,084 entities against 1,929 gold ones (it over-predicts).

Cost (Tesla T4, batch 16, fp16, adapter not merged): 59.48 tokens per Hindi test sentence, 45.39 answer tokens,
269.9 s for the whole test split (0.312 s per sentence), peak memory 3.22 GB.


### Error analysis (Part 4, item 5)

All 602 error items on the 867-row test split were classified automatically
(`src/error_analysis.py`; counts reconcile with the scorer: 329 missed gold
entities, 484 spurious predictions). I then read a random sample of 40 items
(seed 0) by hand, judging whether the automatic kind was right and who was
right (`outputs/error_sample.md`, tallied by `src/review_tally.py`).

| Kind | Items | Share | What would fix it (proposals, not tested) |
|---|--:|--:|---|
| spurious (model tags something gold does not) | 273 | 45.3% | Hard negatives in training: generic nouns (college, party), festivals, abbreviations and slogans labelled O. |
| boundary (right entity, wrong span) | 139 | 23.1% | Make the title/prefix convention uniform in training data ("गांव", "ईडी", dateline words such as "निस"); extend the honorific rule to these prefixes. |
| missed (gold entity not predicted) | 118 | 19.6% | More LOC/ORG examples with short names and abbreviations (जीआरपी, कासना). 64% of missed gold entities were near-misses with the wrong span or type, so many are boundary problems in disguise. |
| type (right span, wrong type) | 40 | 6.6% | Largely inherent: LOC vs ORG for states and places that act as institutions. More context or a larger model; small expected gain. |
| boundary_and_type | 32 | 5.3% | Same fixes as boundary plus type. |

Type confusions, gold to model: LOC to ORG 20, ORG to LOC 17, LOC to PER 13,
ORG to PER 11, PER to ORG 7, PER to LOC 4. Boundary errors split into too long
(89) and too short (77), with 4 partial overlaps and 1 stray function word.

**Manual reading of 40 items:** the automatic kind was right in 39. In 24 the
gold label was right and the model made a real mistake, in 9 the model was
right and the gold label was wrong (22.5%, 95% Wilson interval 12-38%), and 7
were ambiguous. About 40% of sampled errors (95% interval 26-55%) are therefore
not clean model mistakes. Examples of wrong gold labels: "शृृंखला" (series)
tagged LOC, "शोकसभा" (condolence meeting) tagged ORG, "साई" (Sports Authority
of India) tagged PER. The sample is small and the headline scores are computed
against the gold labels as published, so I did not change any of them.


## Model choice
**Base model:** `meta-llama/Llama-3.2-1B-Instruct`, 1,235,814,400 parameters counted on the loaded model (model card states: 1.23B).
Licence: Llama 3.2 Community License (research use allowed).

Candidates were compared on three things, in this order: fit with the GPU's numeric precision, Hindi
tokenizer cost, and measured speed. All numbers are from a free Colab Tesla T4 (no bf16 support).

| Model | Total params | Tokens per Hindi sentence | fp16 activation headroom used | Train tok/s | Generation tok/s |
|---|---|---|---|---|---|
| **Llama-3.2-1B-Instruct** | 1.236B | 57.6 | 0.6% | 1,660 | 235 |
| Gemma-3-1b-it | 1.000B | 28.3 | 93.2% | 1,206 | 109 |
| Qwen3.5-0.8B | 0.873B (0.752B text part) | 46.2 | 0.1% | 833 | 63 |
| Qwen2.5-1.5B-Instruct | 1.544B | 99.6 | 11.4% | 1,171 | 103 |
| Qwen3-1.7B | 2.032B | 99.6 | not run | not run | not run |

Tokens per sentence were measured on 2,000 random TRAIN sentences (never on test). The instruct variant was chosen so that the zero-shot baseline can follow a format instruction.

## Training
LoRA fine-tune of `meta-llama/Llama-3.2-1B-Instruct` with my own training loop (`src/train_lora.py`) on a free
Colab Tesla T4 (15.6 GB, no bf16): fp16 autocast, fp32 LoRA weights, GradScaler.

| Setting | Value |
|---|---|
| Data | `train.jsonl`, 30,000 rows, 1 epoch (936 optimizer steps) |
| LoRA | r=16, alpha=32, dropout 0.05, all 7 linear projections |
| Batch | micro-batch 4 x 8 accumulation = 32 |
| Optimiser | AdamW, lr 2e-4, 5% warmup, cosine decay, weight decay 0.01, clip 1.0 |
| Loss | cross-entropy on answer tokens only (JSON plus end-of-turn token) |
| Checkpoint choice | lowest validation loss (validation only), evaluated every 100 steps |
| GPU time | 54.5 min for training plus validation, peak memory 9.18 GB |

50 of the 30,000 rows were longer than 512 tokens and were dropped (29,950 used), which is why there are 936
optimizer steps rather than 938. Validation loss fell from 0.2147 to 0.0577 per answer token
(`outputs/runs/main/loss_curve.png`). This is agreement with machine labels, not an F1 gain; test results are
in the Results section. The loss was still falling at the end of the epoch, so the model is probably under-trained.


## 2. Data decisions

Source: `ai4bharat/naamapadam`, Hindi config. Train and validation labels are machine-projected through word
alignment; the test split is human-labelled. The dataset card says 437 test rows, but the file has 867 (3 are
empty); I use the file and score all 867.

### Dataset card versus the data

I checked the dataset card and the loading script against the downloaded files. What does not match:

| Card or script says | The data shows |
|---|---|
| Test split of 437 rows | `hi_test.json` has **867** rows (the assessment brief also says 867); 3 have no entities |
| Licence CC0 (card) | The loading script's header says **CC BY-NC 4.0**. I kept CC0 for my derived dataset because the card and the brief both say CC0, but anyone reusing it beyond this assessment should check the original source's terms |
| Field names: card `words` / `ner`, loading script `tokens` / `ner_tags` | Raw files use `words` / `ner` with string tags such as `B-ORG`; the script renames the fields |

Found by checking, and not mentioned on the card: broken BIO sequences in every split (0.39% of train rows, 0.42% of validation, and 0.81% of the human-labelled test split); 22,605 exact duplicate rows in train; and sentence overlap between splits (357 validation sentences also in test, 16 distinct train sentences exact in test, 559 shared by train and validation). All are handled as described below.

**How noisy are the machine labels?** On the 357 sentences that occur in both the machine-labelled validation
split and the human-labelled test split, the machine labels score overall F1 0.77 against the human ones
(ORG 0.70), 56% of those sentences have identical entity lists, and 44% differ. That is a ceiling worth keeping
in mind for every number in this report.

### Kinds of label error in the machine labels (examples)

Found by running one detector per kind over train and reading 8 examples each (all in `outputs/noise_examples.md`, counts in `outputs/noise_analysis.json`). Entities are shown as `[tokens]TYPE`, exactly as labelled. Row numbers are train rows.

| Kind | Train row | Labels as given | What is wrong |
|---|---|---|---|
| Function words glued to entities | 207846 | `[इन्फैंट्री ब्रिगेड और]ORG [जम्मू - कश्मीर]LOC [में राष्ट्रीय]ORG रायफल बटालियन` | "और" (and) is glued to the end of one entity and "में" (in) to the start of the next; "रायफल बटालियन" is left outside the Rashtriya Rifles battalion |
| Entity swallows a whole clause | 256218 | `[मानहानि विरोधी लीग के अध्यक्ष इब्राहीम फोक्समन ने की उस आज्ञा की तुलना]ORG` | A full clause ("the Anti-Defamation League's president Abraham Foxman compared that order") is one ORG; the real entities are the league and the person |
| Wrong type on a fragment | 514053 | `[मानव संसाधन विकास मंत्रालय जम्मू - कश्मीर छात्र विनिमय कार्यक्रम मैत्री यात्रा संपन्न हुआ]PER` | A headline fragment ("... Maitri Yatra concluded") is tagged as a person |
| Place or noun tagged as a person | 636686 | `[दिल्ली के]PER [रानी झांसी रोड]LOC [पर अनाज]PER मंडी` | "दिल्ली के" (of Delhi) and "पर अनाज" (on grain) are tagged PER, with the postposition inside the span |
| Split names | 592403 | `[शिवाजी]PER पार्क चौपाटी , [बड़ा]LOC [मस्जिद बांद्रा]LOC` | "Shivaji Park Chowpatty" gets only its first word, as a person; "Bada Masjid Bandra" is cut into two adjacent places |
| Punctuation inside spans | 93767, 68076 | `[आईएएस ) ,]ORG [भारतीय विदेश सेवा (]ORG` ; `[शॉन मार्श ,]PER` | Brackets, commas and "और" (and) are part of the entity spans |

The quality rules below target these structural kinds (broken tag sequences, adjacent same-type spans, spans starting or ending with function words or punctuation). Wrong-type labels on a well-formed span are mostly invisible to them, which is why 44% of audited sentences still differ from the human labels after filtering.  

The cleaned data is published as
[Mayank2803/hindi-ner-naamapadam-clean](https://huggingface.co/datasets/Mayank2803/hindi-ner-naamapadam-clean)
(filtered `default` config and an `unfiltered_ablation` config).



### Entity definition (implemented in `src/ner_utils.py`, covered by `tests/test_ner_utils.py`)
1. **Token cleaning:** remove U+200E, U+200F, U+2061, U+202A (the only invisible characters found in raw data),
   normalise to Unicode NFC, and strip edge whitespace. NFC only rewrites canonically equivalent text. It changes
   940 of 22.0M train tokens (908 rows) and 26 val tokens, and **0 test tokens**, so the test gold is identical to
   the raw data. ZWNJ/ZWJ are kept (legitimate in Devanagari). Tokens that become empty are dropped together with
   their tags. Applied identically to train, val and test. (NFC was added after finding that Qwen tokenizers
   normalise text to NFC, which would have broken exact character matching.)
2. **Sentence text** = cleaned tokens joined by a single space.
3. **Entity text** = the entity's tokens joined by a single space (always a substring of the sentence).
4. **BIO decoding (lenient):** an `I-X` continues the current entity only if that entity has type X,
   otherwise it starts a new entity of type X. (The raw data has broken sequences even in the
   human-labelled test set: train 0.39% of rows, val 0.42%, test 0.81%.)
5. **Empty rows** (3 in test: rows 156, 272, 331) keep their position and output `{"entities": []}`.
6. **JSON format:** `json.dumps(obj, ensure_ascii=False)`, key order `text`, `type`.
7. **Scoring duplicates:** count-aware matching (implemented in `src/score.py`).


### Training set construction (Step 12)
Code: `src/dataset_rules.py`, `src/build_dataset.py`. Counts: `outputs/dataset_stats.json`.

1. **Leak control uses sentences only.** Test labels are never read for building the data. Matching is exact
   and also after normalisation (NFC, letters and combining marks only, casefolded). The normalised check
   found 61 more train rows and 7 more validation rows than exact matching. In total 81 train rows
   (20 exact + 61 normalised) were removed for overlapping the test split.
2. **Duplicates** are removed within each split (22,605 in train, first copy kept). Step 4 found zero label
   conflicts among repeats. The pool went from 985,787 to 963,101 train rows.
3. **Validation** excludes every sentence that is in test or in train (357 + 7 + 543 rows; 5 further rows were
   removed by the other pool rules), is cleaned with the same rules as train, and is sampled to 1,000 rows
   (seed 0) for fast checkpoint selection. 994 of these fit in 512 tokens and were used.
4. **Quality rules** were chosen from train evidence and from reading 8 examples per detector (Step 11).
   "Removed" counts credit the first rule that fires; "flagged alone" counts every hit.

| Rule | Removed | Flagged alone |
|---|---:|---:|
| Q1 broken BIO sequence | 3,732 | 3,732 |
| Q2 adjacent same-type entities | 31,215 | 32,592 |
| Q3 ORG/LOC starts with function word or punctuation | 3,185 | 6,779 |
| Q4 ORG/LOC starts with an honorific (not "श्री लंका") | 730 | 821 |
| Q5 PER starts with punctuation | 275 | 537 |
| Q6 entity ends with function word, punctuation or honorific | 10,451 | 24,425 |
| Q7 entity without letters | 196 | 717 |
| Q8 minority type for a >=90% majority string | 11,842 | 13,218 |
| Q9 missed entity (frequent entity token tagged O) | 2,077 | 2,546 |
| Q10 sentence under 50% Devanagari | 8,552 | 9,140 |
| Q11 violation left by the honorific fix | 6 | n/a |

   These removed 72,261 rows in total, leaving 890,840. Full rule text: `outputs/dataset_rules.md`.

5. **Honorific fix:** a leading honorific (and a following ".") in a PER entity is retagged O. 72.9% of
   train PER entities already follow this convention (41,194 against 15,317). 11,839 rows changed.
6. **Kept on purpose:** very long entities (6+ tokens). In the reading they were mixed, and filtering them
   would teach the model that long names do not exist.
7. **Size:** 30,000 rows per run, a uniform random sample (seed 0) of the 890,840-row clean pool. The limit is
   free-GPU time, not data. The ablation set is a 30,000-row sample of the 963,101-row pool with only the
   leak, duplicate and empty-row rules.
8. **Limits:** the rules flag about 10% of rows, while 44% of audited sentences disagree with human labels,
   so most label noise is not removable by rules. The filtered set also has fewer entities per row
   (2.04 against 2.21), which the ablation cannot separate from label quality.

## 3. What did not work
- **The data filtering did not measurably help.** Filtered against unfiltered 30k-row training gave +0.7 F1 points
  (95% CI -0.5 to +2.0, includes zero). Most label noise is invisible to rules (about 10% of rows flagged, 44% of
  audited sentences differ from human labels), and the filter also changed entities per row and sentence length.
  One seed per condition, so seed variance is not measured.
- **Prompting alone was not enough.** The few-shot baseline produced invalid output on 5.54% of sentences and was
  weak on ORG (F1 0.39).
- **Gemma-3-1b-it** has the cheapest Hindi tokens (28.3 per sentence) but used 93% of the fp16 range in a
  single forward pass on a T4 and generated 2x slower than Llama.
- **Qwen3.5-0.8B** fell back to slow reference kernels, needed 11.9 GB at batch 4 and skipped 7 of 20 optimiser
  steps in fp16. Installing the optimised kernels was not tried.
- **Qwen2.5-1.5B-Instruct** works but needs 2.35x the tokens per training example.
- **Qwen3-1.7B** was dropped before any GPU run: 2.032B parameters on the Hub (card says 1.7B) and an
  identical tokenizer to Qwen2.5.
- **Noisy gold labels cap the score.** In my hand review of 40 random errors, 9 were wrong gold labels and 7 were
  ambiguous, so part of the remaining error is not the model's fault. I did not change the test labels.
- **Small planning slip:** I estimated 938 training steps and got 936, because rows longer than 512 tokens are dropped.
- The probe's un-tuned generations used a prompt without the output schema, so they are not baseline numbers.
- Full details: EXPERIMENT_LOG.md.

## 4. Next steps (one more week / bigger GPU)

These are plans, not results.

**With one more week (same free hardware):**
1. Train 3 seeds per condition, so the filtering comparison has a real variance estimate instead of one run each.
2. Hand-label 100 validation sentences to measure label noise directly instead of inferring it.
3. Add hard negatives (generic nouns, festivals, abbreviations labelled outside) and extend the honorific rule to
   prefixes such as "गांव" and "ईडी". These target the two largest error groups (spurious 45%, boundary 28%).
4. Compare against an encoder token-classification baseline, to see whether generation is needed at all.

**With a bigger GPU (A100 or similar):**
1. Train on the full 890k filtered rows instead of 30k, in bf16. The loss was still falling after one epoch.
2. Try a larger base model (3B-8B) and check whether the LOC/ORG confusions shrink.
3. Merge the adapter for faster inference and re-measure the cost numbers.

## 5. Resources used
- Data: `ai4bharat/naamapadam` (Mhaske et al., "Naamapadam: A Large-Scale Named Entity Annotated Data for Indic
  Languages", ACL 2023).
- Base model: `meta-llama/Llama-3.2-1B-Instruct` (Llama 3.2 Community License).
- Method: LoRA (Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", 2021).
- Libraries: PyTorch, Hugging Face `transformers`, `peft`, `accelerate`, `datasets`, `huggingface_hub`.
- Compute: Google Colab (Tesla T4, 15.6 GB). Logged in `outputs/gpu_ledger.md`.
- **AI assistance:** I used Claude (Anthropic) as a coding and planning assistant throughout: step-by-step
  design, code, tests and drafting of this report. I ran every script myself, every number in this report is
  produced by code in this repo, and I read and judged the 40 sampled errors myself.
- Full list: [RESOURCES.md](RESOURCES.md).


## 6. How to reproduce

Everything is seeded (seed 0). Model and dataset versions are pinned: base model revision
`9213176726f574b556790deb65791e0c5aa438b6`, dataset revision `79c2a1344cf30d17264b391d3566c50814276140`
(both recorded in `outputs/runs/main/run_info.json`). GPU numerics can differ slightly between GPU types,
and timings depend on the hardware.

**0. Access.** Accept the Llama 3.2 licence on the `meta-llama/Llama-3.2-1B-Instruct` page and log in
(`huggingface-cli login`, or a Colab secret named `HF_TOKEN`).

**1. Setup** (CPU is enough for steps 1-3; steps 5-6 need a GPU and `requirements-gpu.txt`):

    git clone https://github.com/Mayankkvv/hindi-ner-finetune
    cd hindi-ner-finetune
    python -m venv .venv
    .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt pytest

**2. Data and gold labels:**

    python -m src.download_data
    python -m src.build_gold        # writes data/processed/test_gold.jsonl

**3. Check the reported numbers without a GPU** (re-scores the committed raw outputs; seeded bootstrap,
so the score files are reproduced exactly):

    python -m pytest -q             # 89 tests
    python -m src.score --pred outputs/predictions/main/raw_test.jsonl --name finetuned_main --baseline outputs/baseline/test_few_shot.jsonl
    python -m src.score --pred outputs/predictions/ablation_unfiltered/raw_test.jsonl --name ablation_unfiltered --baseline outputs/baseline/test_few_shot.jsonl
    python -m src.score --pred outputs/predictions/main/raw_test.jsonl --name main_vs_unfiltered --baseline outputs/predictions/ablation_unfiltered/raw_test.jsonl
    python -m src.score --pred outputs/baseline/test_few_shot.jsonl --name baseline_strict
    python -m src.score --pred predictions.jsonl --name final   # F1 0.7974

**4. Rebuild the training data** (optional: training downloads the published dataset at the pinned
revision; the SHA-256 of the file used for training is in `run_info.json`). Needs the full raw download
and takes a while:

    python -m src.build_dataset     # defaults: 30,000 train rows, 1,000 validation rows, seed 0

**5. Baseline** (GPU, few-shot prompt v1; writes `outputs/baseline/`):

    python -m src.baseline

**6. Fine-tune** (GPU; about 55 minutes on a Colab T4; the default checkpoint folder is `/content/checkpoints`,
change it with `--ckpt-dir` elsewhere; `--no-hub-push` stops it pushing to the Hub):

    python -m src.train_lora --run-name main --train-file train --no-hub-push
    python -m src.train_lora --run-name ablation_unfiltered --train-file train_unfiltered --no-hub-push

**7. Predict with the published adapter** (GPU; greedy decoding, batch 16, prints the cost numbers):

    python -m src.predict --adapter Mayank2803/Llama-3.2-1B-Hindi-NER-LoRA --name main_repro

Pass a local adapter folder to `--adapter` to evaluate your own training run. The ablation adapter is not
published; retrain it with the second command in step 6, or re-score its committed predictions in step 3.

**8. Final predictions, error analysis and the manual review tally:**

    python -m src.make_predictions --raw outputs/predictions/main/raw_test.jsonl
    python -m src.error_analysis
    python -m src.review_tally      # reads my hand-filled outputs/error_sample.md

Expected overall F1 (95% CI): baseline 0.5026 (0.4739-0.5302), fine-tuned 0.7974 (0.7759-0.8176),
unfiltered ablation 0.7903 (0.7668-0.8113).