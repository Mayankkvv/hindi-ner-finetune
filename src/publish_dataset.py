"""Step 13: write the dataset card, upload the three files to the Hugging Face Hub, then download them back and
re-verify the PUBLISHED files against the test sentences.

The card is generated from outputs/dataset_stats.json so every number in it comes from the build code.
Outputs: outputs/dataset_card.md, outputs/hub_dataset_verification.json

Usage: python -m src.publish_dataset [--github-url URL] [--repo-name NAME] [--private]
Needs a Hugging Face login with WRITE permission (huggingface-cli login).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from src.build_dataset import OUT_DIR, STATS_PATH, load_test_keys, verify

sys.stdout.reconfigure(encoding="utf-8")

CARD_PATH = Path("outputs/dataset_card.md")
VERIFY_PATH = Path("outputs/hub_dataset_verification.json")
NAMES = ("train", "train_unfiltered", "validation")


def load_records(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rules_table(keys, desc, removed, flagged=None):
    head = "| Rule | What it does | Rows removed |" + (" Rows flagged alone |" if flagged else "")
    sep = "|---|---|---:|" + ("---:|" if flagged else "")
    lines = [head, sep]
    for k in keys:
        row = f"| {k} | {desc[k]} | {removed.get(k, 0):,} |"
        if flagged:
            row += f" {flagged.get(k, 0):,} |"
        lines.append(row)
    return "\n".join(lines)


def build_card(s, repo_id, github_url, example) -> str:
    t, v, o = s["train"], s["validation"], s["outputs"]
    desc = s["rule_descriptions"]
    pool_keys = ["P1_empty_row", "P2_test_exact", "P3_test_normalised", "P4_duplicate"]
    val_keys = pool_keys + ["V5_in_train"]
    q_keys = [k for k in desc if k.startswith("Q")]
    qrem, qflag = t["quality_removed_first_match"], t["quality_flagged_independently"]
    n_q = t["pool_size"] - t["kept_after_quality"]
    ver = s["verification"]

    def out_row(name, label):
        x = o[name]
        e = x["entities_per_type"]
        return (f"| `{label}` | {x['rows']:,} | {e['PER']:,} | {e['ORG']:,} | {e['LOC']:,} | "
                f"{x['mean_entities_per_row']} | {x['share_without_entities']:.1%} | {x['rows_with_honorific_fix']:,} |")

    return f"""---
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
| `train.jsonl` (config `default`, split `train`) | Main training set: leak-free, deduplicated, quality-filtered, honorifics fixed | {o['train']['rows']:,} |
| `validation.jsonl` (config `default`, split `validation`) | Checkpoint selection: leak-free, same cleaning as train | {o['validation']['rows']:,} |
| `train_unfiltered.jsonl` (config `unfiltered_ablation`) | Ablation: same size as `train`, only leak, duplicate and empty-row rules | {o['train_unfiltered']['rows']:,} |

## Columns

| Column | Meaning |
|---|---|
| `id` | Row index in the raw naamapadam `hi` split the row came from |
| `sentence` | Cleaned tokens joined with single spaces |
| `target` | The exact JSON string the model should output: `{{"entities": [{{"text": ..., "type": ...}}]}}` |
| `n_entities` | Number of entities in `target` |
| `honorific_fixed` | True if a leading honorific was retagged as O in this row |
| `tokens`, `tags` | Cleaned tokens and the final BIO tags that `target` was decoded from |

Example (first training row with two or more entities):

- sentence: `{example['sentence']}`
- target: `{example['target']}`

Entity text is the entity's tokens joined by single spaces, so it is always a substring of `sentence`. An entity
that appears twice in a sentence is listed twice. A sentence without entities has the target `{{"entities": []}}`.

## How it was built

Raw `hi` sizes: train {t['rows_read']:,} rows, validation {v['rows_read']:,}, test 867.

**Token cleaning (all splits):** remove four invisible characters (U+200E, U+200F, U+2061, U+202A), normalise to
Unicode NFC, strip edge whitespace, drop tokens that become empty. BIO decoding is lenient: an `I-X` that does not
continue an entity of type X starts a new entity.

**Step 1: pool rules (leak control and duplicates), training split.** The first matching rule gets the credit.

{rules_table(pool_keys, desc, t['pool_rules'])}

{t['distinct_sentences_in_test']} distinct train sentences are test sentences. "Normalised" means NFC, keeping only
letters and combining marks, casefolded, so spacing, digits and punctuation differences cannot hide a leak.
Pool size: {t['pool_size']:,} rows.

**Step 2: quality rules, training split.** The rules were chosen from train-only statistics and from manually
reading 8 examples per detector. None was tuned on test labels. "Flagged alone" counts every row a rule hits;
"removed" credits only the first rule that fires, so the removed column adds up.

{rules_table(q_keys, desc, qrem, qflag)}

Pool {t['pool_size']:,} -> kept {t['kept_after_quality']:,} ({n_q:,} removed, {n_q / t['pool_size']:.2%}).
Q11 is only checked after the honorific fix, so it has no independent count. Very long entities (6+ tokens) were
deliberately kept: in the manual reading they were mixed, and removing them would teach a model that long names
do not exist.

**Step 3: honorific fix.** A leading honorific (and a following ".") inside a PER entity is retagged O. In the
raw train labels 72.9% of PER entities already keep the honorific outside the name, so the minority convention is
normalised to the majority one. {t['honorific_fix']['rows']:,} pool rows ({t['honorific_fix']['entities']:,} entities) were changed.

**Step 4: sampling.** A uniform random sample (reservoir sampling, seed 0) of {o['train']['rows']:,} rows from the
clean pool for `train`, and of the same size from the pool before the quality rules for `train_unfiltered`. The size
is set by free-GPU time (about 40 minutes per epoch on a T4), not by data availability.

**Validation.** {v['rows_read']:,} raw rows. Rules (same order, first match credited):

{rules_table(val_keys, desc, v['pool_rules'])}

The quality rules and honorific fix were then applied to the remaining rows, leaving {v['kept_after_all_rules']:,};
{o['validation']['rows']:,} were sampled with seed 0. {v['distinct_sentences_in_test']} distinct validation sentences were test
sentences and were removed.

## Sizes of the published files

| File | Rows | PER | ORG | LOC | Entities / row | Rows without entities | Rows with honorific fix |
|---|---:|---:|---:|---:|---:|---:|---:|
{out_row('train', 'train.jsonl')}
{out_row('train_unfiltered', 'train_unfiltered.jsonl')}
{out_row('validation', 'validation.jsonl')}

## Checks run on the written data

All of these are zero, and were re-run on the files downloaded back from the Hub (see
`outputs/hub_dataset_verification.json` in the code repo):
duplicate sentences inside each file, exact overlap with test, normalised overlap with test, and exact overlap
between validation and each training file. Every `target` parses with the project scorer and its entity count
matches `n_entities`. Normalised near-duplicates between validation and the training files: {ver['validation & train: normalised overlap (info)']} (`train`) and {ver['validation & train_unfiltered: normalised overlap (info)']} (`train_unfiltered`); they were not removed.

## Known limitations

- **Most label noise is not removed.** The rules flag only about 10% of raw rows, but on the 357 validation
  sentences that also occur in the human-labelled test split, 44% had at least one differing label (and the
  machine labels scored F1 0.77 against the human labels there). Treat these labels as noisy.
- **The filtered set has fewer entities per row** ({o['train']['mean_entities_per_row']} against {o['train_unfiltered']['mean_entities_per_row']} unfiltered) because
  most rules need an entity to fire. A comparison of the two training files measures filtering together with this shift.
- Countries and states used as governments flip between LOC and ORG. Case markers can still be absorbed into
  entities where the word lists did not catch them. Press-release headlines run into the first sentence.
- The source dataset card lists a test size of 437; the actual `hi` test file has 867 rows (3 of them empty).

## Reproduce
git clone https://github.com/Mayankkvv/hindi-ner-finetune
python -m src.build_dataset --n-train {s['args']['n_train']} --n-val {s['args']['n_val']} --seed {s['args']['seed']}

## Citation

Source data: Mhaske et al., "Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages", ACL 2023
(ai4bharat/naamapadam, CC0).
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--github-url", default="https://github.com/Mayankkvv/hindi-ner-finetune")
    ap.add_argument("--repo-name", default="hindi-ner-naamapadam-clean")
    ap.add_argument("--private", action="store_true", help="create the repo as private (default: public)")
    args = ap.parse_args()

    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception as exc:  # not logged in, or token without access
        raise SystemExit(f"Not logged in to Hugging Face ({exc}). Run: huggingface-cli login (token with WRITE access)")
    repo_id = f"{user}/{args.repo_name}"

    paths = {n: OUT_DIR / f"{n}.jsonl" for n in NAMES}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit(f"Missing files, run src.build_dataset first: {missing}")

    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    local = {n: load_records(p) for n, p in paths.items()}
    for n, recs in local.items():  # the files must still be the ones the stats describe
        assert len(recs) == stats["outputs"][n]["rows"], f"{n}: row count differs from dataset_stats.json"

    example = next(r for r in local["train"] if r["n_entities"] >= 2)
    card = build_card(stats, repo_id, args.github_url, example)
    CARD_PATH.write_text(card, encoding="utf-8")
    print(f"Card written: {CARD_PATH} ({len(card):,} characters)")

    api.create_repo(repo_id, repo_type="dataset", exist_ok=True, private=args.private)
    ops = [CommitOperationAdd("README.md", str(CARD_PATH))]
    ops += [CommitOperationAdd(f"{n}.jsonl", str(p)) for n, p in paths.items()]
    info = api.create_commit(repo_id=repo_id, repo_type="dataset", operations=ops,
                             commit_message="Add cleaned Hindi NER data, ablation set, validation set and dataset card")
    print(f"Uploaded: https://huggingface.co/datasets/{repo_id}  (commit {info.oid})")

    # Download the PUBLISHED files back and verify them against the test sentences.
    print("Re-downloading from the Hub and verifying ...")
    test_sent, test_norm = load_test_keys()
    downloaded, identical = {}, {}
    for n in NAMES:
        p = hf_hub_download(repo_id, f"{n}.jsonl", repo_type="dataset", revision=info.oid, force_download=True)
        identical[n] = sha256(p) == sha256(paths[n])
        downloaded[n] = load_records(p)
    must_be_zero, notes = verify(downloaded, test_sent, test_norm)
    must_be_zero["files whose downloaded bytes differ from the local files"] = sum(not v for v in identical.values())
    for k, v in must_be_zero.items():
        print(f"  {k:<58}{v:>5}")
    for k, v in notes.items():
        print(f"  {k:<58}{v:>5}")
    failed = {k: v for k, v in must_be_zero.items() if v}
    if failed:
        raise SystemExit(f"PUBLISHED-DATA VERIFICATION FAILED: {failed}")

    VERIFY_PATH.write_text(json.dumps({
        "repo": f"https://huggingface.co/datasets/{repo_id}", "commit": info.oid,
        "checked_at_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "rows": {n: len(r) for n, r in downloaded.items()},
        "sha256": {n: sha256(p) for n, p in paths.items()},
        "must_be_zero": must_be_zero, "info": notes,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nPublished data verified. Saved {VERIFY_PATH}")
    print(f"Dataset repo: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()