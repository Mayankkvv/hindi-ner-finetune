"""Pick the few-shot examples for the baseline prompt.

Deterministic and rule-based, TRAIN sentences only, never a sentence that appears in test.
Rule: take the fixed 2,000-sentence train sample (seed 0), shuffle it with seed 0, and keep rows with
8-25 tokens and well-formed BIO tags. Select
  - the first 5 rows that have 2-4 entities covering at least two different types, and
  - the first row with no entities (placed in the middle of the list).
Use --skip <train row id> to drop a row you judge mislabelled; the rule then moves on to the next one.
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from src.model_candidates import sample_train
from src.ner_utils import bio_to_entities, dumps, sentence_text, to_target

sys.stdout.reconfigure(encoding="utf-8")

GOLD = Path("data/processed/test_gold.jsonl")
OUT = Path("outputs/fewshot_examples.json")
N_WITH_ENTITIES = 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", type=int, nargs="*", default=[], help="train row ids to drop")
    args = ap.parse_args()

    with open(GOLD, encoding="utf-8") as f:
        test_sentences = {json.loads(line)["sentence"] for line in f}
    rows = sample_train(2000, 0)
    random.Random(0).shuffle(rows)

    with_ents, empty = [], None
    for r in rows:
        if r["idx"] in args.skip or not 8 <= len(r["tokens"]) <= 25:
            continue
        sentence = sentence_text(r["tokens"])
        if sentence in test_sentences:
            continue
        ents = bio_to_entities(r["tokens"], r["tags"])
        if sum(t.startswith("B-") for t in r["tags"]) != len(ents):
            continue  # broken BIO sequence
        if not ents:
            empty = empty or (r, sentence, ents)
        elif len(ents) <= 4 and len({e["type"] for e in ents}) >= 2 and len(with_ents) < N_WITH_ENTITIES:
            with_ents.append((r, sentence, ents))
        if len(with_ents) == N_WITH_ENTITIES and empty is not None:
            break

    coverage = Counter(t for _, _, ents in with_ents for t in {e["type"] for e in ents})
    if len(with_ents) < N_WITH_ENTITIES or empty is None or min(coverage[t] for t in ("PER", "ORG", "LOC")) < 2:
        sys.exit(f"Selection rule not satisfied: {len(with_ents)} examples, empty={empty is not None}, "
                 f"type coverage={dict(coverage)}. Paste this to Claude.")

    ordered = with_ents[:2] + [empty] + with_ents[2:]
    examples = [{"train_row_idx": r["idx"], "sentence": s, "answer": to_target(ents)} for r, s, ents in ordered]

    print(f"Selected {len(examples)} few-shot examples; entity-type coverage: {dict(coverage)}\n")
    for i, ex in enumerate(examples, 1):
        print(f"[{i}] train row id {ex['train_row_idx']}")
        print(f"    sentence: {ex['sentence']}")
        print(f"    answer:   {dumps(ex['answer'])}\n")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"skipped": args.skip, "examples": examples}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()