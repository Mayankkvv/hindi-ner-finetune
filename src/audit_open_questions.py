"""Step 4 audit: resolve the open questions left by inspect_data.py.

Q1. Are the odd gaps inside tokens real characters or a console display artifact?
Q2. Which test rows are empty? (predictions.jsonl still needs one line for each)
Q3. In sentences shared between splits, do the labels agree? Do repeated sentences
    inside one split ever carry conflicting labels?
Q4. How do machine labels (train/val) and human labels (test) treat honorifics?
"""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Hindi text in a Windows console needs UTF-8 output.
sys.stdout.reconfigure(encoding="utf-8")

RAW = Path("data/raw/hi")
OUT = Path("outputs/data_audit.json")
FILES = {"train": "hi_train.json", "val": "hi_val.json", "test": "hi_test.json"}

# Invisible or unusual characters that could silently break string matching
# (control chars, no-break space, soft hyphen, zero-width chars, BOM, replacement char).
ODD_CHARS = re.compile(
    r"[\u0000-\u001f\u007f-\u009f\u00a0\u00ad\u1680\u180e\u2000-\u200f"
    r"\u2028-\u202f\u205f-\u206f\ufeff\ufffd]"
)
ANY_WHITESPACE = re.compile(r"\s")
HONORIFICS = {"श्री", "श्रीमती", "सुश्री", "श्रीमान", "डॉ", "डॉ.", "प्रो", "प्रो."}


def find_file(name: str) -> Path:
    hits = [p for p in RAW.rglob(name) if not p.name.startswith("._")]
    if not hits:
        sys.exit(f"{name} not found under {RAW}. Did Step 2 finish?")
    return hits[0]


def read_rows(path: Path):
    """Yield (0-based line index in the file, parsed row) for every non-blank line."""
    with open(path, encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if line.strip():
                yield line_idx, json.loads(line)


def fingerprint(words) -> bytes:
    return hashlib.md5(" ".join(words).encode("utf-8")).digest()


def tag_digest(tags) -> bytes:
    return hashlib.md5("|".join(tags).encode("utf-8")).digest()[:8]


def codepoints(s: str) -> str:
    return " ".join(f"U+{ord(c):04X}" for c in s)


def scan(path: Path, wanted_keys=None):
    """One streaming pass. Returns (summary, seen, wanted_tags).

    seen:        sentence fingerprint -> label digest of its first occurrence
    wanted_tags: same, but only kept for fingerprints in wanted_keys (used for train,
                 so we never hold 985k sentences in memory)
    """
    rows = odd_tokens = dups = dup_conflicts = 0
    invalid, ws_examples = [], []
    odd = Counter()
    honor = defaultdict(Counter)
    per_entities = per_honorific = 0
    seen, wanted_tags = {}, {}

    for line_idx, row in read_rows(path):
        rows += 1
        words, tags = row.get("words") or [], row.get("ner") or []
        if not words or len(words) != len(tags):
            reason = "empty" if not words else "length_mismatch"
            invalid.append({"line_index": line_idx, "reason": reason, "raw_row": row})
            continue

        key, digest = fingerprint(words), tag_digest(tags)
        if key in seen:
            dups += 1
            dup_conflicts += seen[key] != digest
        else:
            seen[key] = digest
        if wanted_keys is not None and key in wanted_keys and key not in wanted_tags:
            wanted_tags[key] = digest

        for w, t in zip(words, tags):
            bad = ODD_CHARS.findall(w)
            if bad:
                odd_tokens += 1
                odd.update(f"U+{ord(c):04X}" for c in bad)
            if ANY_WHITESPACE.search(w) and len(ws_examples) < 5:
                ws_examples.append({"line_index": line_idx, "token": w, "codepoints": codepoints(w)})
            if w in HONORIFICS:
                honor[w][t] += 1
            if t == "B-PER":
                per_entities += 1
                per_honorific += w in HONORIFICS

    summary = {
        "rows": rows,
        "invalid_rows": invalid,
        "tokens_with_unusual_characters": odd_tokens,
        "unusual_code_points": dict(odd.most_common(10)),
        "whitespace_token_examples": ws_examples,
        "repeat_rows_inside_split": dups,
        "repeat_rows_with_conflicting_labels": dup_conflicts,
        "PER_entities": per_entities,
        "PER_entities_starting_with_honorific": per_honorific,
        "share_PER_starting_with_honorific": round(per_honorific / max(per_entities, 1), 4),
        "honorific_token_tags": {w: dict(c.most_common()) for w, c in honor.items()},
    }
    return summary, seen, wanted_tags


def compare(a: dict, b: dict) -> dict:
    shared = a.keys() & b.keys()
    same = sum(1 for k in shared if a[k] == b[k])
    return {
        "shared_sentences": len(shared),
        "identical_labels": same,
        "different_labels": len(shared) - same,
    }


def main() -> None:
    # Q1: exact code points of the token that looked like it had a wide gap.
    first_val_row = next(read_rows(find_file(FILES["val"])))[1]
    tok = next((w for w in first_val_row["words"] if w.startswith("जुर")), None)
    q1 = {"token": tok, "length_in_characters": len(tok) if tok else None,
          "codepoints": codepoints(tok) if tok else None}
    print("===== Q1: the token that looked like it had a wide gap =====")
    print(json.dumps(q1, indent=2, ensure_ascii=False))

    # Small splits first: their sentence fingerprints tell us what to remember from train.
    print("\nScanning val and test ...")
    val, val_seen, _ = scan(find_file(FILES["val"]))
    test, test_seen, _ = scan(find_file(FILES["test"]))
    print("Scanning train (1-2 minutes) ...")
    wanted = set(val_seen) | set(test_seen)
    train, _, train_wanted = scan(find_file(FILES["train"]), wanted_keys=wanted)

    summaries = {"train": train, "val": val, "test": test}
    for name, s in summaries.items():
        print(f"\n===== {name} =====")
        print(json.dumps(s, indent=2, ensure_ascii=False))

    comparisons = {
        "val_vs_test": compare(val_seen, test_seen),
        "train_vs_test": compare(train_wanted, test_seen),
        "train_vs_val": compare(train_wanted, val_seen),
    }
    print("\n===== Q3: do shared sentences carry the same labels? =====")
    print(json.dumps(comparisons, indent=2))

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(
        json.dumps({"q1_token": q1, "splits": summaries, "label_agreement_on_shared_sentences": comparisons},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()