"""Turn the raw model outputs into the final predictions.jsonl: one line per test row, in test order, in the exact
JSON format the assessment specifies, then verify that scoring the file gives the same result as the raw outputs.

A valid output is rebuilt from its parsed entities (keys: text, type, real Hindi characters). An invalid output is kept
visible as a JSON string, never silently turned into an empty answer. (The main adapter had 0 invalid outputs.)

Usage: python -m src.make_predictions --raw outputs/predictions/main/raw_test.jsonl --out predictions.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

from src.ner_utils import dumps
from src.score import boot_indices, load_gold, load_predictions, parse_output, score_run


def to_prediction_line(raw: str) -> str:
    """One output line (no newline inside). Valid -> canonical JSON object; invalid -> the raw text as a JSON string."""
    ents, err = parse_output(raw)
    if err is None:
        return dumps({"entities": [{"text": t, "type": ty} for t, ty in ents]})
    return json.dumps(raw, ensure_ascii=False)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default="predictions.jsonl")
    ap.add_argument("--gold", default="data/processed/test_gold.jsonl")
    args = ap.parse_args()

    gold = load_gold(args.gold)
    n = len(gold)
    raws = load_predictions(args.raw, n)
    lines = [to_prediction_line(r) for r in raws]
    assert len(lines) == n and all("\n" not in ln for ln in lines)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {args.out}: {len(lines)} lines (one per test row, in test order)")

    # verification: every line is JSON, and the scores equal the scores of the raw outputs
    parsed = [json.loads(ln) for ln in lines]
    n_obj = sum(isinstance(p, dict) for p in parsed)
    idx = boot_indices(n, 200, 0)
    a = score_run(gold, raws, idx)
    b = score_run(gold, load_predictions(args.out, n), idx)
    same = (a["normalised"]["overall"]["f1"] == b["normalised"]["overall"]["f1"]
            and a["counts"] == b["counts"] and a["invalid"]["count"] == b["invalid"]["count"])
    print(f"lines that are JSON objects: {n_obj}/{n} | invalid outputs: {b['invalid']['count']}")
    print(f"overall F1 from raw outputs {a['normalised']['overall']['f1']:.4f} | from {args.out} "
          f"{b['normalised']['overall']['f1']:.4f} | identical scores and counts: {same}")
    if not same:
        raise SystemExit("predictions.jsonl scores differently from the raw outputs. Stop and investigate.")
    print("First 2 lines:")
    for ln in lines[:2]:
        print(" ", ln)


if __name__ == "__main__":
    main()