"""Step 12: build the processed training and validation sets.

Reads the raw TRAIN / VALIDATION files and the cleaned test gold sentences (sentences only, used for leak checks).
No test LABEL is used anywhere. Every rule, and how many rows it removed, is written to outputs/dataset_stats.json
and outputs/dataset_rules.md.

Outputs (data/processed/hf_dataset/, git-ignored, uploaded to the Hub in the next step):
  train.jsonl             main training set: leak-free, deduplicated, quality-filtered, honorifics fixed
  train_unfiltered.jsonl  ablation set: same size, only the pool rules (empty/leak/duplicate), no quality rules, no fix
  validation.jsonl        leak-free, cleaned with the same quality rules, used for checkpoint selection

Usage: python -m src.build_dataset [--n-train 30000] [--n-val 1000] [--seed 0]
"""
import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

from src.analyze_noise import find, pass1
from src.dataset_rules import POST_FIX_RULE, QUALITY_RULES, apply_quality, norm_key
from src.ner_utils import ENTITY_TYPES, bio_to_entities, dumps, read_split, sentence_text, to_target
from src.score import parse_output

sys.stdout.reconfigure(encoding="utf-8")

GOLD = Path("data/processed/test_gold.jsonl")
OUT_DIR = Path("data/processed/hf_dataset")
STATS_PATH = Path("outputs/dataset_stats.json")
RULES_MD = Path("outputs/dataset_rules.md")

POOL_RULES = {
    "P1_empty_row": "Row has no tokens after cleaning.",
    "P2_test_exact": "Sentence is identical to a test sentence (leak).",
    "P3_test_normalised": "Sentence matches a test sentence after normalisation, but not exactly (near-duplicate leak).",
    "P4_duplicate": "Exact repeat of an earlier sentence in the same split (first copy kept).",
    "V5_in_train": "VALIDATION only: sentence also occurs in the raw train split.",
}


def h(sentence: str) -> bytes:
    return hashlib.blake2b(sentence.encode("utf-8"), digest_size=16).digest()


class Reservoir:
    """Uniform random sample of k items from a stream (Algorithm R), deterministic for a given seed."""

    def __init__(self, k: int, seed: int):
        self.k, self.rng, self.n, self.items = k, random.Random(seed), 0, []

    def add(self, item) -> None:
        self.n += 1
        if len(self.items) < self.k:
            self.items.append(item)
        else:
            j = self.rng.randrange(self.n)
            if j < self.k:
                self.items[j] = item


def load_test_keys():
    """Test SENTENCES only (never labels): exact set and normalised set."""
    sentences = set()
    with open(GOLD, encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)["sentence"]
            if s:
                sentences.add(s)
    normalised = {norm_key(s) for s in sentences}
    normalised.discard("")
    return sentences, normalised


def pool_rows(path, counts, test_sent, test_norm, seen, block_keys=None, test_hits=None):
    """Yield (idx, tokens, tags) of rows passing the pool rules. Each removal is credited to the FIRST rule that hits."""
    for r in read_split(path):
        counts["rows_read"] += 1
        tokens = r["tokens"]
        if not tokens:
            counts["P1_empty_row"] += 1
            continue
        s = sentence_text(tokens)
        key = h(s)
        is_dup = key in seen
        seen.add(key)
        if s in test_sent:
            counts["P2_test_exact"] += 1
            if test_hits is not None:
                test_hits.add(s)
            continue
        if norm_key(s) in test_norm:
            counts["P3_test_normalised"] += 1
            continue
        if is_dup:
            counts["P4_duplicate"] += 1
            continue
        if block_keys is not None and key in block_keys:
            counts["V5_in_train"] += 1
            continue
        counts["rows_pass_pool"] += 1
        yield r["idx"], tokens, r["tags"]


def new_quality_stats():
    return {"flagged": Counter(), "removed_first": Counter(), "rows_fixed": 0, "entities_fixed": 0, "fix_examples": []}


def quality_stage(rows, corpus, q, on_unfiltered, on_filtered):
    """Run the quality rules. Calls on_unfiltered for every pool row and on_filtered for every kept row."""
    ent_types, tok_total, tok_ent = corpus
    for idx, tokens, tags in rows:
        on_unfiltered((idx, tokens, tags, False))
        status, flags, new_tags, n_fix = apply_quality(tokens, tags, ent_types, tok_total, tok_ent)
        for f in flags:
            q["flagged"][f] += 1
        if status == "drop":
            q["removed_first"][flags[0]] += 1
            continue
        if status == "drop_after_fix":
            q["removed_first"][POST_FIX_RULE] += 1
            continue
        if n_fix:
            q["rows_fixed"] += 1
            q["entities_fixed"] += n_fix
            if len(q["fix_examples"]) < 5:  # the first 5 encountered, not hand-picked
                q["fix_examples"].append({
                    "id": idx, "sentence": sentence_text(tokens),
                    "before": dumps(to_target(bio_to_entities(tokens, tags))),
                    "after": dumps(to_target(bio_to_entities(tokens, new_tags)))})
        on_filtered((idx, tokens, new_tags, bool(n_fix)))


def make_records(items):
    records = []
    for idx, tokens, tags, fixed in sorted(items, key=lambda x: x[0]):
        ents = bio_to_entities(tokens, tags)
        sentence = sentence_text(tokens)
        assert all(e["text"] in sentence for e in ents), f"entity not a substring, row {idx}"
        records.append({"id": idx, "sentence": sentence, "target": dumps(to_target(ents)),
                        "n_entities": len(ents), "honorific_fixed": fixed, "tokens": tokens, "tags": tags})
    return records


def describe(records):
    per_type, no_entity = Counter(), 0
    for r in records:
        ents = bio_to_entities(r["tokens"], r["tags"])
        per_type.update(e["type"] for e in ents)
        no_entity += not ents
    n = len(records)
    return {"rows": n, "entities_per_type": {t: per_type[t] for t in ENTITY_TYPES},
            "entities_total": sum(per_type.values()),
            "mean_entities_per_row": round(sum(per_type.values()) / n, 3),
            "rows_without_entities": no_entity, "share_without_entities": round(no_entity / n, 4),
            "mean_tokens_per_row": round(sum(len(r["tokens"]) for r in records) / n, 2),
            "rows_with_honorific_fix": sum(r["honorific_fixed"] for r in records)}


def verify(files, test_sent, test_norm):
    """Re-check the written data. Anything non-zero in `must_be_zero` stops the script."""
    must_be_zero, info = {}, {}
    sets = {}
    for name, recs in files.items():
        sents = [r["sentence"] for r in recs]
        sets[name] = set(sents)
        must_be_zero[f"{name}: duplicate sentences"] = len(sents) - len(sets[name])
        must_be_zero[f"{name}: exact overlap with test"] = len(sets[name] & test_sent)
        must_be_zero[f"{name}: normalised overlap with test"] = len({norm_key(s) for s in sents} & test_norm)
        bad = 0
        for r in recs:
            ents, _ = parse_output(r["target"])
            bad += ents is None or len(ents) != r["n_entities"]
        must_be_zero[f"{name}: targets the scorer cannot parse"] = bad
    for a in ("train", "train_unfiltered"):
        must_be_zero[f"validation & {a}: exact overlap"] = len(sets["validation"] & sets[a])
        info[f"validation & {a}: normalised overlap (info)"] = len(
            {norm_key(s) for s in sets["validation"]} & {norm_key(s) for s in sets[a]})
    info["train & train_unfiltered: shared sentences (info)"] = len(sets["train"] & sets["train_unfiltered"])
    return must_be_zero, info


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def table(title, counts, rules, flagged=None):
    lines = [f"\n{title}", f"{'rule':<40}{'removed':>10}" + (f"{'flagged alone':>15}" if flagged is not None else "")]
    for name in rules:
        row = f"{name:<40}{counts.get(name, 0):>10,}"
        if flagged is not None:
            row += f"{flagged.get(name, 0):>15,}"
        lines.append(row)
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=30000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()

    train_path, val_path = find("hi_train.json"), find("hi_val.json")
    test_sent, test_norm = load_test_keys()
    print(f"test sentences for leak checks: {len(test_sent)} exact, {len(test_norm)} normalised")

    print("Pass 1/2: train corpus statistics (for rules Q8 and Q9) ...")
    ent_types, tok_total, tok_ent, _, _ = pass1(train_path)
    corpus = (ent_types, tok_total, tok_ent)
    print(f"  done in {time.time() - t0:.0f}s")

    print("Pass 2/2: train pool rules, quality rules, sampling ...")
    tc, train_keys, train_test_hits = Counter(), set(), set()
    res_f, res_u = Reservoir(args.n_train, args.seed), Reservoir(args.n_train, args.seed)
    tq = new_quality_stats()
    quality_stage(pool_rows(train_path, tc, test_sent, test_norm, train_keys, None, train_test_hits),
                  corpus, tq, res_u.add, res_f.add)
    print(f"  done in {time.time() - t0:.0f}s")

    print("Validation: pool rules + quality rules ...")
    vc, val_test_hits, val_kept = Counter(), set(), []
    vq = new_quality_stats()
    quality_stage(pool_rows(val_path, vc, test_sent, test_norm, set(), train_keys, val_test_hits),
                  corpus, vq, lambda item: None, val_kept.append)
    n_val = min(args.n_val, len(val_kept))
    val_sample = random.Random(args.seed).sample(val_kept, n_val)

    files = {"train": make_records(res_f.items), "train_unfiltered": make_records(res_u.items),
             "validation": make_records(val_sample)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, recs in files.items():
        write_jsonl(OUT_DIR / f"{name}.jsonl", recs)

    # ---- report
    print(table("TRAIN pool rules (first matching rule gets the credit):", tc, list(POOL_RULES)[:4]))
    print(f"  distinct train sentences that are test sentences: {len(train_test_hits)}")
    print(f"  rows read {tc['rows_read']:,} -> rows in pool {res_u.n:,}")
    qrules = list(QUALITY_RULES) + [POST_FIX_RULE]
    print(table("TRAIN quality rules (applied to the pool):", tq["removed_first"], qrules, tq["flagged"]))
    print(f"  pool {res_u.n:,} -> kept {res_f.n:,}  (removed {res_u.n - res_f.n:,}, {1 - res_f.n / res_u.n:.2%})")
    print(f"  honorific fix: {tq['rows_fixed']:,} rows, {tq['entities_fixed']:,} PER entities retagged")
    print(table("VALIDATION pool rules:", vc, list(POOL_RULES)))
    print(f"  distinct validation sentences that are test sentences: {len(val_test_hits)}")
    print(table("VALIDATION quality rules:", vq["removed_first"], qrules, vq["flagged"]))
    print(f"  validation kept after all rules: {len(val_kept):,}; sampled {n_val:,}")

    summaries = {name: describe(recs) for name, recs in files.items()}
    print("\nOutput files:")
    for name, s in summaries.items():
        print(f"  {name:<18}{s['rows']:>7,} rows | entities {s['entities_per_type']} | "
              f"{s['share_without_entities']:.1%} without entities | honorific-fixed rows {s['rows_with_honorific_fix']}")

    must_be_zero, info = verify(files, test_sent, test_norm)
    print("\nVerification (all must be 0):")
    for k, v in must_be_zero.items():
        print(f"  {k:<55}{v:>6}")
    for k, v in info.items():
        print(f"  {k:<55}{v:>6}")
    failed = {k: v for k, v in must_be_zero.items() if v}
    if failed:
        raise SystemExit(f"VERIFICATION FAILED: {failed}")

    STATS_PATH.parent.mkdir(exist_ok=True)
    STATS_PATH.write_text(json.dumps({
        "args": vars(args),
        "train": {"pool_rules": {k: tc[k] for k in list(POOL_RULES)[:4]}, "rows_read": tc["rows_read"],
                  "distinct_sentences_in_test": len(train_test_hits), "pool_size": res_u.n,
                  "quality_removed_first_match": dict(tq["removed_first"]),
                  "quality_flagged_independently": dict(tq["flagged"]), "kept_after_quality": res_f.n,
                  "honorific_fix": {"rows": tq["rows_fixed"], "entities": tq["entities_fixed"],
                                    "first_5_examples": tq["fix_examples"]}},
        "validation": {"pool_rules": {k: vc[k] for k in POOL_RULES}, "rows_read": vc["rows_read"],
                       "distinct_sentences_in_test": len(val_test_hits),
                       "quality_removed_first_match": dict(vq["removed_first"]),
                       "quality_flagged_independently": dict(vq["flagged"]), "kept_after_all_rules": len(val_kept)},
        "outputs": summaries, "verification": {**must_be_zero, **info},
        "rule_descriptions": {**POOL_RULES, **QUALITY_RULES, POST_FIX_RULE: "Honorific fix left a rule violation."},
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    desc = {**POOL_RULES, **QUALITY_RULES, POST_FIX_RULE: "The honorific fix itself left a rule violation."}
    md = ["| Rule | What it does | Train: removed | Train: flagged alone |", "|---|---|---:|---:|"]
    for k in list(POOL_RULES)[:4]:
        md.append(f"| {k} | {desc[k]} | {tc[k]:,} | n/a |")
    for k in qrules:
        md.append(f"| {k} | {desc[k]} | {tq['removed_first'].get(k, 0):,} | {tq['flagged'].get(k, 0):,} |")
    RULES_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_DIR}\\*.jsonl, {STATS_PATH}, {RULES_MD}  (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()