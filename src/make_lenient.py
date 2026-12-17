"""Diagnostic only: pull the first JSON object out of a raw model output (drops code fences and chatter).

It does NOT repair the schema, so wrong keys, wrong types and truncated JSON stay invalid.
Usage: python -m src.make_lenient --inp outputs/baseline/test_few_shot.jsonl --out outputs/baseline/test_few_shot_lenient.jsonl
"""
import argparse
import json


def extract(raw: str) -> str:
    start = raw.find("{")
    if start == -1:
        return raw
    try:
        obj, _ = json.JSONDecoder().raw_decode(raw[start:])
    except ValueError:
        return raw
    return json.dumps(obj, ensure_ascii=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    changed = total = 0
    with open(args.inp, encoding="utf-8") as fin, open(args.out, "w", encoding="utf-8") as fout:
        for line in fin:
            rec = json.loads(line)
            new = extract(rec["output"])
            changed += new != rec["output"]
            total += 1
            rec["output"] = new
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{total} rows, {changed} rewritten -> {args.out}")


if __name__ == "__main__":
    main()