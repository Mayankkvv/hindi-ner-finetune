"""Part 4 item 5: error analysis of the fine-tuned model on the test split.

Every error is sorted into a kind by fixed rules (see KINDS below), so the counts cover ALL errors and must reconcile
with the official scorer. A random sample of N items (seed 0) is written for manual reading.

Outputs: outputs/error_analysis.json (counts), outputs/error_items.jsonl (every error item),
         outputs/error_sample.md (the sample to read in your editor).
Usage: python -m src.error_analysis [--n-sample 40]
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from src.analyze_noise import FUNCTION_WORDS, HONORIFICS, PUNCT
from src.score import load_gold, load_predictions, norm_text, parse_output

FILLER = FUNCTION_WORDS | PUNCT
FN_KINDS = ("type", "boundary", "boundary_and_type", "missed")   # kinds that contain one missed gold entity
FP_KINDS = ("type", "boundary", "boundary_and_type", "spurious")  # kinds that contain one spurious prediction


def unmatched(gold_ents, pred_ents):
    """Count-aware exact matching on (normalised text, type), like the scorer. Returns (gold left over, predictions left over)."""
    g = Counter((norm_text(t), ty) for t, ty in gold_ents)
    p = Counter((norm_text(t), ty) for t, ty in pred_ents)
    common = g & p
    return sorted((g - common).elements()), sorted((p - common).elements())


def pair_up(G, P):
    """Pair leftover gold (G) and predicted (P) entities. Returns a list of (kind, gold or None, pred or None)."""
    G, P, items = list(G), list(P), []
    for g in list(G):                      # 1) same text, different type
        for p in P:
            if g[0] == p[0]:
                items.append(("type", g, p))
                G.remove(g)
                P.remove(p)
                break
    while True:                            # 2) overlapping words, best overlap (Jaccard) first
        best = None
        for g in G:
            gs = set(g[0].split())
            for p in P:
                ps = set(p[0].split())
                inter = len(gs & ps)
                if inter:
                    score = inter / len(gs | ps)
                    if best is None or score > best[0]:
                        best = (score, g, p)
        if best is None:
            break
        _, g, p = best
        items.append(("boundary" if g[1] == p[1] else "boundary_and_type", g, p))
        G.remove(g)
        P.remove(p)
    items += [("missed", g, None) for g in G]   # 3) nothing overlaps
    items += [("spurious", None, p) for p in P]
    return items


def subkind(kind, g, p) -> str:
    """Finer label for boundary errors, from which words differ."""
    if kind not in ("boundary", "boundary_and_type"):
        return ""
    gs, ps = set(g[0].split()), set(p[0].split())
    if gs < ps:
        extra = ps - gs
        if extra <= FILLER:
            return "too long: extra function word or punctuation"
        if extra <= HONORIFICS:
            return "too long: honorific included"
        return "too long: extra content words"
    if ps < gs:
        missing = gs - ps
        if missing <= HONORIFICS:
            return "too short: honorific dropped"
        return "too short: content words dropped"
    return "partial overlap (neither contains the other)"


def collect_items(gold, raws):
    items = []
    for i, (g, raw) in enumerate(zip(gold, raws)):
        pred, err = parse_output(raw)
        pred = pred or []                  # an invalid output counts as no entities, like the scorer
        gold_ents = [(e["text"], e["type"]) for e in g["gold"]["entities"]]
        G, P = unmatched(gold_ents, pred)
        sentence = norm_text(g["sentence"])
        for kind, gg, pp in pair_up(G, P):
            items.append({"row": i, "kind": kind, "subkind": subkind(kind, gg, pp), "gold": gg, "pred": pp,
                          "pred_not_in_sentence": bool(pp) and pp[0] not in sentence,
                          "invalid_output": err is not None, "sentence": g["sentence"]})
    return items


def fmt(ent) -> str:
    return f"[{ent[1]}] {ent[0]}" if ent else "(nothing)"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="outputs/predictions/main/raw_test.jsonl")
    ap.add_argument("--scores", default="outputs/scores_finetuned_main.json")
    ap.add_argument("--gold", default="data/processed/test_gold.jsonl")
    ap.add_argument("--n-sample", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    gold = load_gold(args.gold)
    items = collect_items(gold, load_predictions(args.raw, len(gold)))

    kinds = Counter(it["kind"] for it in items)
    sub = Counter((it["kind"], it["subkind"]) for it in items if it["subkind"])
    confusion = Counter(f"{it['gold'][1]} -> {it['pred'][1]}" for it in items if it["kind"] in ("type", "boundary_and_type"))
    missed_by = Counter(it["gold"][1] for it in items if it["kind"] == "missed")
    spurious_by = Counter(it["pred"][1] for it in items if it["kind"] == "spurious")
    not_in_sentence = sum(it["pred_not_in_sentence"] for it in items)

    fn_items = sum(kinds[k] for k in FN_KINDS)
    fp_items = sum(kinds[k] for k in FP_KINDS)
    counts = json.loads(Path(args.scores).read_text(encoding="utf-8"))["counts"]
    fn_scorer = sum(c["fn"] for c in counts.values())
    fp_scorer = sum(c["fp"] for c in counts.values())
    ok = (fn_items, fp_items) == (fn_scorer, fp_scorer)

    total = len(items)
    print(f"{total} error items from {len(gold)} test rows")
    print(f"\n{'kind':<20}{'items':>7}{'share':>8}")
    for k in ("type", "boundary", "boundary_and_type", "missed", "spurious"):
        print(f"{k:<20}{kinds[k]:>7}{kinds[k] / total:>8.1%}")
    print("\nBoundary subkinds:")
    for (k, s), v in sub.most_common():
        print(f"  {k:<18}{s:<48}{v:>5}")
    print(f"\nType confusions (gold -> model): {dict(confusion.most_common())}")
    print(f"Missed by gold type: {dict(missed_by)} | spurious by predicted type: {dict(spurious_by)}")
    print(f"Error items whose predicted text is not in the sentence: {not_in_sentence}")
    print(f"\nReconciliation with the scorer: missed {fn_items} vs {fn_scorer}, spurious {fp_items} vs {fp_scorer} -> "
          f"{'OK' if ok else 'MISMATCH'}")
    if not ok:
        raise SystemExit("Error items do not reconcile with outputs/scores_finetuned_main.json. Stop and investigate.")

    out = Path("outputs")
    (out / "error_items.jsonl").write_text(
        "\n".join(json.dumps(it, ensure_ascii=False) for it in items) + "\n", encoding="utf-8")
    (out / "error_analysis.json").write_text(json.dumps({
        "error_items": total, "kinds": dict(kinds), "boundary_subkinds": {f"{k}: {s}": v for (k, s), v in sub.items()},
        "type_confusions_gold_to_model": dict(confusion), "missed_by_gold_type": dict(missed_by),
        "spurious_by_predicted_type": dict(spurious_by), "predicted_text_not_in_sentence": not_in_sentence,
        "reconciles_with_scorer": {"missed_items": fn_items, "scorer_fn": fn_scorer,
                                   "spurious_items": fp_items, "scorer_fp": fp_scorer}}, indent=2, ensure_ascii=False),
        encoding="utf-8")

    sample = sorted(random.Random(args.seed).sample(items, min(args.n_sample, total)), key=lambda x: (x["row"], x["kind"]))
    lines = [f"# Error sample: {len(sample)} random error items (seed {args.seed}) from {total}\n",
             "For each item: is the automatic kind right, and who is right, the model (M), the gold label (G) or is it ambiguous (A)?\n"]
    for k, it in enumerate(sample, 1):
        tag = it["kind"] + (f" / {it['subkind']}" if it["subkind"] else "")
        lines += [f"\n## {k}. row {it['row']} | automatic kind: {tag}\n", f"sentence: {it['sentence']}\n",
                  f"gold:  {fmt(it['gold'])}", f"model: {fmt(it['pred'])}\n",
                  "your check -> kind OK? (Y/N; if N, the right kind): ____ | who is right? (M/G/A): ____\n"]
    (out / "error_sample.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved outputs/error_analysis.json, error_items.jsonl and error_sample.md ({len(sample)} items to read)")


if __name__ == "__main__":
    main()