# Experiment log

Newest entries at the bottom. For each entry: what I tried, what happened, what I decided.

## Setup
- Assessment received: 2026-12-15 07:36 pm 
- Deadline (5 days later): 2026-12-20
- Repo created, virtual environment set up.


## Step 2: Raw data download and dataset-card check
- Downloaded hi_IndicNER_v1.0.zip directly via huggingface_hub, pinned to the repo commit in
  outputs/data_source.json (load_dataset() not used: repo uses a loading script).
- Row counts found: train = ____, val = ____, test = ____ (card says test = 437, PDF says 867).
- Raw keys found: ____ (card says words/ner; loading script renames to tokens/ner_tags).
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