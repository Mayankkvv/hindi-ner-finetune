"""Build the cleaned gold file for the test split and run integrity checks.

Output: data/processed/test_gold.jsonl  (one line per test row, in test order; git-ignored)
        outputs/gold_stats.json         (small, committed)
"""
import json
import sys
from collections import Counter
from pathlib import Path

from src.ner_utils import ENTITY_TYPES, bio_to_entities, dumps, read_split, sentence_text, to_target

# Hindi text in a Windows console needs UTF-8 output.
sys.stdout.reconfigure(encoding="utf-8")

RAW = Path("data/raw/hi")
GOLD_PATH = Path("data/processed/test_gold.jsonl")
STATS_PATH = Path("outputs/gold_stats.json")


def main() -> None:
    path = next(p for p in RAW.rglob("hi_test.json") if not p.name.startswith("._"))
    with open(path, encoding="utf-8") as f:
        raw_lines = sum(1 for _ in f)

    rows = list(read_split(path))  # 867 rows: small enough to hold in memory
    print(f"raw lines in file: {raw_lines} | rows parsed: {len(rows)}")

    b_tags, decoded = Counter(), Counter()
    empty_idx, not_substring = [], 0
    rows_with_entity = rows_with_repeated_entity = dropped_tokens = 0
    gold = []

    for r in rows:
        tokens, tags = r["tokens"], r["tags"]
        dropped_tokens += r["n_tokens_dropped"]
        if not tokens:
            empty_idx.append(r["idx"])
        b_tags.update(t[2:] for t in tags if t.startswith("B-"))

        ents = bio_to_entities(tokens, tags)
        sentence = sentence_text(tokens)
        decoded.update(e["type"] for e in ents)
        not_substring += sum(e["text"] not in sentence for e in ents)
        rows_with_entity += bool(ents)
        keys = [(e["text"], e["type"]) for e in ents]
        rows_with_repeated_entity += len(keys) != len(set(keys))

        gold.append({"idx": r["idx"], "sentence": sentence, "gold": to_target(ents)})

    GOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GOLD_PATH, "w", encoding="utf-8") as f:
        for rec in gold:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "raw_lines": raw_lines,
        "rows": len(rows),
        "empty_rows_idx": empty_idx,
        "rows_with_at_least_one_entity": rows_with_entity,
        "B_tags_per_type": {t: b_tags[t] for t in ENTITY_TYPES},
        "decoded_entities_per_type": {t: decoded[t] for t in ENTITY_TYPES},
        "decoded_total": sum(decoded.values()),
        "extra_entities_started_by_orphan_I_tags": sum(decoded.values()) - sum(b_tags.values()),
        "tokens_dropped_by_cleaning": dropped_tokens,
        "entities_whose_text_is_not_a_substring_of_the_sentence": not_substring,
        "rows_with_a_repeated_identical_gold_entity": rows_with_repeated_entity,
    }
    STATS_PATH.parent.mkdir(exist_ok=True)
    STATS_PATH.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("\nFirst row with entities, as the target string:")
    first = next(g for g in gold if g["gold"]["entities"])
    print("  sentence:", first["sentence"])
    print("  target:  ", dumps(first["gold"]))
    print(f"\nSaved {GOLD_PATH} and {STATS_PATH}")


if __name__ == "__main__":
    main()