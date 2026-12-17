"""Find and measure kinds of label error in the machine-labelled TRAIN data.

All statistics that drive detectors come from TRAIN only. The only use of test labels is part B, an audit of how
often the machine labels (validation side) disagree with the human labels (test side) on sentences that appear in
both. No rule is tuned on it.
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.ner_utils import bio_to_entities, read_split, sentence_text
from src.score import GROUPS, metrics_from_totals, row_counts

sys.stdout.reconfigure(encoding="utf-8")

RAW = Path("data/raw/hi")
GOLD = Path("data/processed/test_gold.jsonl")
OUT_JSON = Path("outputs/noise_analysis.json")
OUT_MD = Path("outputs/noise_examples.md")

FUNCTION_WORDS = set("""के का की को से में पर ने और तथा एवं या है हैं था थे थी हो भी ही तक यह वह ये वे इस उस इन उन जो कि
लिए साथ द्वारा बाद लेकिन नहीं""".split())
PUNCT = set("।,.;:!?\"'()[]{}-–—/\\|…“”‘’*•")
HONORIFICS = {"श्री", "श्रीमती", "सुश्री", "श्रीमान", "डॉ", "डॉ.", "प्रो", "प्रो."}
DEVANAGARI = re.compile("[\u0900-\u097f]")
MIN_ENTITY_COUNT, MAJORITY_SHARE = 30, 0.90   # minority-type detector
MIN_TOKEN_COUNT, ENTITY_SHARE = 100, 0.97     # missed-entity detector
LONG_ENTITY = 6                               # tokens
N_EXAMPLES = 8

DETECTORS = {
    "1_broken_bio": "An I- tag that does not continue an entity of the same type (orphan I-).",
    "2_adjacent_same_type": "Two entities of the same type directly next to each other (a possibly split name).",
    "3_boundary_start": "Entity STARTS with a function word or punctuation (e.g. 'के', 'में', '(').",
    "4_boundary_end": "Entity ENDS with a function word or punctuation.",
    "5_no_letters": "Entity text contains no letters at all (digits or punctuation only).",
    "6_very_long_entity": f"Entity of {LONG_ENTITY} or more tokens (possibly a whole clause tagged as an entity).",
    "7_minority_type": (f"Entity string seen >= {MIN_ENTITY_COUNT} times in train whose majority type covers >= "
                        f"{MAJORITY_SHARE:.0%}; this occurrence has a different type."),
    "8_missed_entity": (f"A token tagged O that is inside an entity >= {ENTITY_SHARE:.0%} of its >= "
                        f"{MIN_TOKEN_COUNT} occurrences in train (possibly a missed entity)."),
    "9_non_hindi_sentence": "Fewer than half of the tokens contain a Devanagari character.",
}


def find(name):
    return next(p for p in RAW.rglob(name) if not p.name.startswith("._"))


def pass1(path):
    """Corpus statistics: entity string -> type counts; token -> (occurrences, occurrences inside an entity)."""
    ent_types = defaultdict(Counter)
    tok_total, tok_ent = Counter(), Counter()
    rows = ents_total = 0
    for r in read_split(path):
        tokens = r["tokens"]
        if not tokens:
            continue
        rows += 1
        tok_total.update(tokens)
        ents = bio_to_entities(tokens, r["tags"])
        ents_total += len(ents)
        for e in ents:
            ent_types[e["text"]][e["type"]] += 1
            tok_ent.update(tokens[e["start"]:e["end"]])
    return ent_types, tok_total, tok_ent, rows, ents_total


def render(tokens, tags, positions):
    """Sentence with entities in [brackets]TYPE and flagged tokens wrapped in <<...>>."""
    ents = bio_to_entities(tokens, tags)
    starts = {e["start"] for e in ents}
    ends = {e["end"] - 1: e["type"] for e in ents}
    parts = []
    for i, w in enumerate(tokens):
        s = f"<<{w}>>" if i in positions else w
        if i in starts:
            s = "[" + s
        if i in ends:
            s = f"{s}]{ends[i]}"
        parts.append(s)
    return " ".join(parts)


def pass2(path, ent_types, tok_total, tok_ent):
    rng = random.Random(0)
    rows_hit = {d: set() for d in DETECTORS}
    ents_hit = Counter()
    examples = {d: [] for d in DETECTORS}
    honor = Counter()
    n_rows = n_ents = 0

    def flag(name, r, positions, n=1):
        ents_hit[name] += n
        if r["idx"] in rows_hit[name]:
            return
        rows_hit[name].add(r["idx"])
        seen = len(rows_hit[name])
        item = (r["idx"], render(r["tokens"], r["tags"], set(positions)))
        if len(examples[name]) < N_EXAMPLES:
            examples[name].append(item)
        else:
            j = rng.randrange(seen)
            if j < N_EXAMPLES:
                examples[name][j] = item

    for r in read_split(path):
        tokens, tags = r["tokens"], r["tags"]
        if not tokens:
            continue
        n_rows += 1
        ents = bio_to_entities(tokens, tags)
        n_ents += len(ents)

        # 1. broken BIO
        if len(ents) != sum(t.startswith("B-") for t in tags):
            prev, orphans = "O", []
            for i, t in enumerate(tags):
                if t.startswith("I-") and prev not in (t, "B-" + t[2:]):
                    orphans.append(i)
                prev = t
            flag("1_broken_bio", r, orphans, len(orphans))

        prev_end, prev_type = -1, None
        for e in ents:
            s, en, ty, text = e["start"], e["end"], e["type"], e["text"]
            first, last = tokens[s], tokens[en - 1]
            if s == prev_end and ty == prev_type:
                flag("2_adjacent_same_type", r, range(s - 1, en))
            prev_end, prev_type = en, ty
            if first in FUNCTION_WORDS or first in PUNCT:
                flag("3_boundary_start", r, [s])
            if last in FUNCTION_WORDS or last in PUNCT:
                flag("4_boundary_end", r, [en - 1])
            if not any(c.isalpha() for c in text):
                flag("5_no_letters", r, range(s, en))
            if en - s >= LONG_ENTITY:
                flag("6_very_long_entity", r, range(s, en))
            counts = ent_types[text]
            total = sum(counts.values())
            top_type, top_n = counts.most_common(1)[0]
            if total >= MIN_ENTITY_COUNT and top_n / total >= MAJORITY_SHARE and ty != top_type:
                flag("7_minority_type", r, range(s, en))
            if ty == "PER":
                if first in HONORIFICS:
                    honor["PER_entity_starts_with_honorific"] += 1
                elif s > 0 and tokens[s - 1] in HONORIFICS and tags[s - 1] == "O":
                    honor["PER_entity_preceded_by_honorific_tagged_O"] += 1

        missed = [i for i, (w, t) in enumerate(zip(tokens, tags))
                  if t == "O" and w not in PUNCT and tok_total[w] >= MIN_TOKEN_COUNT
                  and tok_ent[w] / tok_total[w] >= ENTITY_SHARE]
        if missed:
            flag("8_missed_entity", r, missed, len(missed))

        if sum(bool(DEVANAGARI.search(w)) for w in tokens) / len(tokens) < 0.5:
            flag("9_non_hindi_sentence", r, [])

    return rows_hit, ents_hit, examples, honor, n_rows, n_ents


def part_b(val_path):
    """AUDIT ONLY: machine labels (validation) against human labels (test) on sentences present in both."""
    gold = {}
    with open(GOLD, encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            gold.setdefault(g["sentence"], g)
    totals = np.zeros((3, 3), dtype=np.int64)
    pairs = identical = 0
    for r in read_split(val_path):
        if not r["tokens"]:
            continue
        g = gold.get(sentence_text(r["tokens"]))
        if g is None:
            continue
        machine = [(e["text"], e["type"]) for e in bio_to_entities(r["tokens"], r["tags"])]
        human = [(e["text"], e["type"]) for e in g["gold"]["entities"]]
        totals += row_counts(human, machine)
        pairs += 1
        identical += sorted(machine) == sorted(human)
    m = metrics_from_totals(totals)
    return {
        "validation_rows_matched_to_test": pairs,
        "rows_with_identical_entity_lists": identical,
        "share_identical": round(identical / pairs, 4),
        "machine_labels_scored_against_human_labels": {
            g: {"precision": round(float(m[i, 0]), 4), "recall": round(float(m[i, 1]), 4), "f1": round(float(m[i, 2]), 4)}
            for i, g in enumerate(GROUPS)
        },
    }


def main() -> None:
    train = find("hi_train.json")
    print("Pass 1/2: corpus statistics ...")
    ent_types, tok_total, tok_ent, rows, ents_total = pass1(train)
    print(f"  {rows:,} rows, {ents_total:,} entities, {len(ent_types):,} distinct entity strings")
    print("Pass 2/2: detectors ...")
    rows_hit, ents_hit, examples, honor, n_rows, n_ents = pass2(train, ent_types, tok_total, tok_ent)

    print(f"\n{'detector':<26}{'rows':>10}{'% rows':>9}{'entities':>11}{'% ents':>8}")
    summary = {}
    for d in DETECTORS:
        summary[d] = {"rows": len(rows_hit[d]), "share_of_rows": round(len(rows_hit[d]) / n_rows, 4),
                      "entities_or_tokens": ents_hit[d], "share_of_entities": round(ents_hit[d] / n_ents, 4)}
        s = summary[d]
        print(f"{d:<26}{s['rows']:>10,}{s['share_of_rows']:>9.2%}{s['entities_or_tokens']:>11,}{s['share_of_entities']:>8.2%}")
    union = set().union(*rows_hit.values())
    print(f"\nrows flagged by at least one detector: {len(union):,} ({len(union) / n_rows:.2%}); "
          f"rows flagged by none: {n_rows - len(union):,}")

    print("\nHonorific convention in PER entities (train):", dict(honor))

    print("\nPart B (AUDIT ONLY): machine labels vs human labels on sentences present in both validation and test")
    b = part_b(find("hi_val.json"))
    print(f"  {b['validation_rows_matched_to_test']} sentences; identical entity lists in {b['share_identical']:.1%}")
    print(f"  {'':<11}{'P':>8}{'R':>8}{'F1':>8}   (machine labels treated as predictions, human as gold)")
    for g, m in b["machine_labels_scored_against_human_labels"].items():
        print(f"  {g:<11}{m['precision']:>8.4f}{m['recall']:>8.4f}{m['f1']:>8.4f}")

    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "train_rows": n_rows, "train_entities": n_ents, "detector_summary": summary,
        "rows_flagged_by_any": len(union), "honorific_convention": dict(honor),
        "thresholds": {"min_entity_count": MIN_ENTITY_COUNT, "majority_share": MAJORITY_SHARE,
                       "min_token_count": MIN_TOKEN_COUNT, "entity_share": ENTITY_SHARE, "long_entity": LONG_ENTITY},
        "part_b_audit": b,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# Label-error examples (train, seed 0). Entities are shown as [tokens]TYPE; flagged tokens as <<token>>.\n"]
    for d, desc in DETECTORS.items():
        s = summary[d]
        lines += [f"\n## {d}\n", f"{desc}\n", f"rows flagged: {s['rows']:,} ({s['share_of_rows']:.2%} of rows)\n"]
        lines += [f"{i}. (row {idx}) {text}\n" for i, (idx, text) in enumerate(sorted(examples[d]), 1)]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()