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
- TO VERIFY in Step 3: tag ID order. The card's example row only looks right if
  3/4 = LOC and 5/6 = ORG, but the loading script lists 3/4 = ORG and 5/6 = LOC.
- Licence conflict: card says CC0, loading script says CC BY-NC 4.0.

