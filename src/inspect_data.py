"""Inspect the raw Hindi naamapadam files and check them against the dataset card.

Streams each split (no full load into RAM) and reports:
  - structure: keys, lengths, valid tag strings, why any row would be rejected
  - label sanity: entity counts per type, share of rows with entities,
    broken BIO sequences (an I- tag that does not continue the same type)
  - token hygiene: tokens containing whitespace
  - exact-duplicate sentences within each split and overlap between splits
"""
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

# Hindi text in a Windows console needs UTF-8 output.
sys.stdout.reconfigure(encoding="utf-8")

RAW = Path("data/raw/hi")
OUT = Path("outputs/data_inspection.json")
SPLITS = {"train": "hi_train.json", "val": "hi_val.json", "test": "hi_test.json"}
VALID_TAGS = {"O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"}
TYPES = ("PER", "ORG", "LOC")


def find_file(name: str) -> Path:
    hits = [p for p in RAW.rglob(name) if not p.name.startswith("._")]
    if not hits:
        sys.exit(f"{name} not found under {RAW}. Did Step 2 finish?")
    return hits[0]


def read_rows(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def sentence_key(words) -> bytes:
    """Compact fingerprint of a sentence's exact token sequence."""
    return hashlib.md5(" ".join(words).encode("utf-8")).digest()


def inspect_split(name: str, path: Path):
    n = 0
    reasons = Counter()        # why rows would be rejected
    unknown_tags = Counter()
    keys_seen = Counter()
    lens = []
    tag_counts = Counter()
    entities = Counter()       # entity type -> number of entities (count of B- tags)
    top_b = {t: Counter() for t in TYPES}
    rows_with_entity = 0
    orphan_rows = orphan_tokens = 0
    ws_rows = ws_tokens = blank_tokens = 0
    seen = set()
    dup_rows = 0

    for row in read_rows(path):
        n += 1
        keys_seen[",".join(sorted(row.keys()))] += 1
        words, tags = row.get("words"), row.get("ner")

        if not words or not tags:
            reasons["missing_or_empty_words_or_ner"] += 1
            continue
        if len(words) != len(tags):
            reasons["words_and_ner_length_differ"] += 1
            continue
        bad = [t for t in tags if t not in VALID_TAGS]
        if bad:
            unknown_tags.update(bad)
            reasons["has_unknown_tag_string"] += 1
            continue

        # ---- structurally valid row from here on ----
        lens.append(len(words))
        tag_counts.update(tags)

        key = sentence_key(words)
        if key in seen:
            dup_rows += 1
        else:
            seen.add(key)

        prev, row_orphans, has_entity = "O", 0, False
        for w, t in zip(words, tags):
            if t.startswith("B-"):
                has_entity = True
                entities[t[2:]] += 1
                top_b[t[2:]][w] += 1
            elif t.startswith("I-"):
                has_entity = True
                # An I-X tag must directly follow B-X or I-X.
                if prev not in (t, "B-" + t[2:]):
                    row_orphans += 1
            prev = t
        rows_with_entity += has_entity
        if row_orphans:
            orphan_rows += 1
            orphan_tokens += row_orphans

        row_ws = sum(1 for w in words if any(c.isspace() for c in w))
        blank_tokens += sum(1 for w in words if not w.strip())
        if row_ws:
            ws_rows += 1
            ws_tokens += row_ws

    valid = len(lens)
    if valid == 0:
        print(f"No valid rows in {name}. Rejection reasons: {dict(reasons)}")
        print(f"Unknown tags seen: {dict(unknown_tags.most_common(10))}")
        sys.exit(1)

    lens_sorted = sorted(lens)
    stats = {
        "rows_read": n,
        "valid_rows": valid,
        "rejected_rows": n - valid,
        "rejection_reasons": dict(reasons),
        "unknown_tags_seen": dict(unknown_tags.most_common(10)),
        "keys_seen": dict(keys_seen),
        "tag_counts": dict(tag_counts.most_common()),
        "entities_per_type": {t: entities[t] for t in TYPES},
        "rows_with_at_least_one_entity": rows_with_entity,
        "share_rows_with_entity": round(rows_with_entity / valid, 4),
        "rows_with_orphan_I_tag": orphan_rows,
        "orphan_I_tokens": orphan_tokens,
        "rows_with_whitespace_inside_a_token": ws_rows,
        "tokens_with_whitespace_inside": ws_tokens,
        "blank_tokens": blank_tokens,
        "duplicate_rows_within_split": dup_rows,
        "distinct_sentences": len(seen),
        "tokens_per_row": {
            "mean": round(statistics.mean(lens), 2),
            "median": statistics.median(lens),
            "p95": lens_sorted[int(0.95 * valid)],
            "max": lens_sorted[-1],
        },
    }
    return stats, seen, top_b


def main() -> None:
    results, keysets, tops = {}, {}, {}
    for name, fname in SPLITS.items():
        path = find_file(fname)
        print(f"Reading {path} ...")
        results[name], keysets[name], tops[name] = inspect_split(name, path)

    for name, stats in results.items():
        print(f"\n===== {name} =====")
        print(json.dumps(stats, indent=2, ensure_ascii=False))

    # Sanity check on the labels: most frequent first words of each entity type.
    top_words = {}
    for name in ("train", "test"):
        print(f"\n===== top 12 words that START an entity ({name}) =====")
        top_words[name] = {}
        for t in TYPES:
            words = [w for w, _ in tops[name][t].most_common(12)]
            top_words[name][t] = words
            print(f"{t}: {' | '.join(words)}")

    # Exact-sentence overlap between splits (distinct sentences).
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    overlap = {f"{a}&{b}": len(keysets[a] & keysets[b]) for a, b in pairs}
    print("\n===== exact-sentence overlap (distinct sentences in common) =====")
    for k, v in overlap.items():
        print(f"{k:<12} {v:>8,}")
    print(f"test sentences also found in val:   {overlap['val&test']:,} of {len(keysets['test']):,}")
    print(f"test sentences also found in train: {overlap['train&test']:,} of {len(keysets['test']):,}")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(
        json.dumps(
            {"splits": results, "overlap_exact": overlap, "top_entity_start_words": top_words},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()