"""Do Unicode-normalisation differences (NFC) matter for this task?

Part A: how many tokens, and how many gold TEST entities, are not in NFC form?
Part B: for each tokenizer, show exactly what differs in sentences that fail the
        round-trip check on the 2,000-sentence TRAIN sample (same sample as Step 7).
Code points are printed as hex so the Windows console cannot hide anything.
"""
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from src.model_candidates import sample_train
from src.ner_utils import clean_token, sentence_text

sys.stdout.reconfigure(encoding="utf-8")

RAW = Path("data/raw/hi")
GOLD = Path("data/processed/test_gold.jsonl")
OUT = Path("outputs/normalisation_check.json")
REPOS = [
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen3.5-0.8B",
    "meta-llama/Llama-3.2-1B-Instruct",
    "google/gemma-3-1b-it",
]


def cp(s: str) -> str:
    return " ".join(f"U+{ord(c):04X}" for c in s)


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def scan_split(path: Path) -> dict:
    """Count cleaned tokens that change under NFC."""
    tokens = changed = rows_hit = 0
    removed = Counter()  # characters that disappear when the token is put in NFC
    examples = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            row_hit = False
            for w in json.loads(line)["words"]:
                w = clean_token(w)
                if not w:
                    continue
                tokens += 1
                n = nfc(w)
                if n != w:
                    changed += 1
                    row_hit = True
                    removed.update(f"U+{ord(c):04X}" for c in set(w) - set(n))
                    if len(examples) < 3:
                        examples.append({"row": i, "before": cp(w), "after_NFC": cp(n)})
            rows_hit += row_hit
    return {
        "tokens": tokens,
        "tokens_not_in_NFC": changed,
        "rows_with_a_non_NFC_token": rows_hit,
        "characters_removed_by_NFC": dict(removed.most_common(10)),
        "examples": examples,
    }


def first_diff(a: str, b: str) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def main() -> None:
    result = {"part_a": {}, "part_b": {}}

    print("=== Part A: tokens that are not in NFC form (after our token cleaning) ===")
    for name, fname in (("train", "hi_train.json"), ("val", "hi_val.json"), ("test", "hi_test.json")):
        path = next(p for p in RAW.rglob(fname) if not p.name.startswith("._"))
        result["part_a"][name] = scan_split(path)
        r = result["part_a"][name]
        print(f"\n{name}: {r['tokens_not_in_NFC']:,} of {r['tokens']:,} tokens "
              f"({r['tokens_not_in_NFC'] / r['tokens']:.4%}) in {r['rows_with_a_non_NFC_token']:,} rows")
        print(f"  characters removed by NFC: {r['characters_removed_by_NFC']}")
        for ex in r["examples"]:
            print(f"  e.g. row {ex['row']}: {ex['before']}  ->  {ex['after_NFC']}")

    gold = [json.loads(line) for line in open(GOLD, encoding="utf-8")]
    ents = [e["text"] for g in gold for e in g["gold"]["entities"]]
    non = [t for t in ents if nfc(t) != t]
    rows_non = sum(any(nfc(e["text"]) != e["text"] for e in g["gold"]["entities"]) for g in gold)
    result["part_a"]["test_gold_entities"] = {
        "entities": len(ents), "not_in_NFC": len(non), "rows_affected": rows_non,
    }
    print(f"\nGOLD TEST ENTITIES not in NFC: {len(non)} of {len(ents)} entities, in {rows_non} of {len(gold)} rows")

    print("\n=== Part B: round-trip failures on the 2,000-sentence TRAIN sample ===")
    rows = sample_train(2000, 0)
    texts = [sentence_text(r["tokens"]) for r in rows]
    for repo in REPOS:
        try:
            tok = AutoTokenizer.from_pretrained(repo)
            ids_list = tok(texts, add_special_tokens=False)["input_ids"]
        except Exception as e:  # noqa: BLE001
            result["part_b"][repo] = {"error": f"{type(e).__name__}: {str(e)[:150]}"}
            print(f"\n{repo}: ERROR {result['part_b'][repo]['error']}")
            continue
        fails = []
        for t, ids in zip(texts, ids_list):
            dec = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if dec != t:
                i = first_diff(t, dec)
                fails.append({
                    "decoded_equals_NFC_of_original": dec == nfc(t),
                    "original_around_first_diff": cp(t[max(0, i - 1): i + 3]),
                    "decoded_around_first_diff": cp(dec[max(0, i - 1): i + 3]),
                })
        result["part_b"][repo] = {
            "failures": len(fails),
            "failures_explained_by_NFC": sum(f["decoded_equals_NFC_of_original"] for f in fails),
            "examples": fails[:4],
        }
        print(f"\n{repo}: {len(fails)} failures; {result['part_b'][repo]['failures_explained_by_NFC']} "
              f"of them are exactly the NFC form of the original")
        for f in fails[:4]:
            print(f"  original: {f['original_around_first_diff']}")
            print(f"  decoded:  {f['decoded_around_first_diff']}  (equals NFC of original: "
                  f"{f['decoded_equals_NFC_of_original']})")

    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()