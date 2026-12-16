"""Scorer for the Hindi NER-as-JSON task (baseline, fine-tuned model, ablations).

PREDICTION FILE: one line per test row, in test order. Each line is either
  {"idx": <row index>, "output": "<raw model text>"}   (our internal format; keeps garbage intact)
  or the model's output itself, e.g. {"entities": [...]}  (the final predictions.jsonl format).

RULES (also in the README):
  1. VALID output: a JSON object with exactly the key "entities", a list of objects that each have
     exactly the keys "text" (non-empty string) and "type" (PER, ORG or LOC). Anything else is INVALID.
  2. An INVALID output counts as "no entities predicted" for that row: its gold entities become
     misses (recall drops, precision is unaffected). The share of invalid outputs is reported.
  3. A prediction matches a gold entity if the types are equal and the texts are equal after
     normalisation: Unicode NFC, strip, collapse whitespace runs. Case-sensitive.
     "strict" = no normalisation (raw string equality), reported alongside.
  4. Duplicates are count-aware: each gold entity can be matched by at most one prediction.
  5. P/R/F1 per type; overall = micro average (pooled counts); macro average also reported.
     A zero denominator gives 0.0.
  6. Confidence intervals: bootstrap over test rows, percentile method.
"""
import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from src.ner_utils import ENTITY_TYPES

TYPES = ENTITY_TYPES  # ("PER", "ORG", "LOC")
GROUPS = list(TYPES) + ["overall", "macro_avg"]


def r4(x) -> float:
    return round(float(x), 4)


# ----------------------------------------------------------------------------- parsing
def parse_output(raw):
    """Rules 1-2. Returns (entities, None) if valid, else (None, reason).

    entities is a list of (text, type) tuples.
    """
    try:
        obj = json.loads(raw)
    except (TypeError, ValueError):
        return None, "not_json"
    if not isinstance(obj, dict) or set(obj) != {"entities"} or not isinstance(obj["entities"], list):
        return None, "wrong_structure"
    ents = []
    for item in obj["entities"]:
        if not isinstance(item, dict) or set(item) != {"text", "type"}:
            return None, "bad_entity_item"
        if not isinstance(item["text"], str) or not item["text"].strip():
            return None, "bad_entity_item"
        if item["type"] not in TYPES:
            return None, "bad_entity_type"
        ents.append((item["text"], item["type"]))
    return ents, None


def norm_text(s: str, normalise: bool = True) -> str:
    """Rule 3: NFC + strip + collapse whitespace (or the raw string when normalise=False)."""
    if not normalise:
        return s
    return " ".join(unicodedata.normalize("NFC", s).split())


# ----------------------------------------------------------------------------- counting
def row_counts(gold_ents, pred_ents, normalise: bool = True):
    """Rules 3-4 for one row. Returns an int array (3 types, 3): [tp, fp, fn] per type."""
    out = np.zeros((len(TYPES), 3), dtype=np.int64)
    for ti, t in enumerate(TYPES):
        g = Counter(norm_text(x, normalise) for x, ty in gold_ents if ty == t)
        p = Counter(norm_text(x, normalise) for x, ty in pred_ents if ty == t)
        tp = sum((g & p).values())  # multiset intersection = count-aware matching
        out[ti] = (tp, sum(p.values()) - tp, sum(g.values()) - tp)
    return out


def untyped_counts(gold_ents, pred_ents):
    """Same matching but the type is ignored (diagnostic only). Returns [tp, fp, fn]."""
    g = Counter(norm_text(x) for x, _ in gold_ents)
    p = Counter(norm_text(x) for x, _ in pred_ents)
    tp = sum((g & p).values())
    return np.array([tp, sum(p.values()) - tp, sum(g.values()) - tp], dtype=np.int64)


def _safe_div(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b != 0)


def metrics_from_totals(totals):
    """totals: (..., 3 types, 3 [tp, fp, fn]) -> (..., 5, 3).

    The 5 groups are PER, ORG, LOC, overall (micro), macro_avg; each row is [P, R, F1].
    """
    tp, fp, fn = totals[..., 0], totals[..., 1], totals[..., 2]

    def prf(tp, fp, fn):
        p, r = _safe_div(tp, tp + fp), _safe_div(tp, tp + fn)
        return np.stack([p, r, _safe_div(2 * p * r, p + r)], axis=-1)

    per_type = prf(tp, fp, fn)                       # (..., 3, 3)
    micro = prf(tp.sum(-1), fp.sum(-1), fn.sum(-1))  # (..., 3)
    macro = per_type.mean(axis=-2)                   # (..., 3)
    return np.concatenate([per_type, micro[..., None, :], macro[..., None, :]], axis=-2)


# ----------------------------------------------------------------------------- bootstrap
def boot_indices(n_rows: int, n_boot: int, seed: int):
    """Row indices of every bootstrap resample. Shared between systems for paired comparisons."""
    return np.random.default_rng(seed).integers(0, n_rows, size=(n_boot, n_rows))


def boot_metrics(rows, idx, chunk: int = 250):
    """rows: (n_rows, 3, 3) per-row counts. Returns (n_boot, 5, 3) metrics, one per resample."""
    parts = [metrics_from_totals(rows[idx[s:s + chunk]].sum(axis=1)) for s in range(0, len(idx), chunk)]
    return np.concatenate(parts)


def paired_delta(rows_a, rows_b, idx):
    """Metric difference (b - a) evaluated on the SAME resamples."""
    point = metrics_from_totals(rows_b.sum(axis=0)) - metrics_from_totals(rows_a.sum(axis=0))
    d = boot_metrics(rows_b, idx) - boot_metrics(rows_a, idx)
    lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
    share = (d <= 0).mean(axis=0)
    return {
        g: {
            "delta_f1": r4(point[gi, 2]),
            "ci95": [r4(lo[gi, 2]), r4(hi[gi, 2])],
            "share_resamples_delta_le_0": r4(share[gi, 2]),
        }
        for gi, g in enumerate(GROUPS)
    }


# ----------------------------------------------------------------------------- scoring a run
def pack(point, lo=None, hi=None):
    out = {}
    for gi, g in enumerate(GROUPS):
        d = {}
        for mi, m in enumerate(("precision", "recall", "f1")):
            d[m] = r4(point[gi, mi])
            if lo is not None:
                d[f"{m}_ci95"] = [r4(lo[gi, mi]), r4(hi[gi, mi])]
        out[g] = d
    return out


def untyped_overall(rows_untyped):
    """Type-ignoring overall P/R/F1 (diagnostic only)."""
    p, r, f = metrics_from_totals(rows_untyped.sum(axis=0).reshape(1, 3))[1]
    return {"precision": r4(p), "recall": r4(r), "f1": r4(f)}


def score_run(gold, raws, idx):
    """gold: rows of test_gold.jsonl. raws: one raw model output string per row."""
    n = len(gold)
    if len(raws) != n:
        raise ValueError(f"{len(raws)} predictions for {n} gold rows")
    errors = Counter()
    rows_norm = np.zeros((n, 3, 3), dtype=np.int64)
    rows_strict = np.zeros((n, 3, 3), dtype=np.int64)
    rows_untyped = np.zeros((n, 3), dtype=np.int64)
    pred_total = pred_not_in_sentence = 0

    for i, (g, raw) in enumerate(zip(gold, raws)):
        ents, err = parse_output(raw)
        if err:
            errors[err] += 1
            ents = []  # rule 2: invalid output = no entities predicted
        gold_ents = [(e["text"], e["type"]) for e in g["gold"]["entities"]]
        rows_norm[i] = row_counts(gold_ents, ents, True)
        rows_strict[i] = row_counts(gold_ents, ents, False)
        rows_untyped[i] = untyped_counts(gold_ents, ents)
        sentence = norm_text(g["sentence"])
        pred_total += len(ents)
        pred_not_in_sentence += sum(norm_text(t) not in sentence for t, _ in ents)

    totals = rows_norm.sum(axis=0)
    boot = boot_metrics(rows_norm, idx)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    n_invalid = sum(errors.values())
    return {
        "n_rows": n,
        "invalid": {"count": n_invalid, "share": r4(n_invalid / n), "reasons": dict(errors)},
        "normalised": pack(metrics_from_totals(totals), lo, hi),
        "strict": pack(metrics_from_totals(rows_strict.sum(axis=0))),
        "untyped_overall": untyped_overall(rows_untyped),
        "counts": {t: {"tp": int(totals[ti, 0]), "fp": int(totals[ti, 1]), "fn": int(totals[ti, 2])}
                   for ti, t in enumerate(TYPES)},
        "pred_entities": {"total": pred_total, "not_in_sentence": pred_not_in_sentence},
        "_rows_norm": rows_norm,  # internal: used for paired comparisons, not written to JSON
    }


# ----------------------------------------------------------------------------- file I/O
def load_gold(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_predictions(path, n_expected: int):
    """One raw output string per line, in order. Blank lines are kept (they are invalid outputs)."""
    raws = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f):
            line = line.rstrip("\n")
            try:
                rec = json.loads(line)
            except ValueError:
                rec = None
            if isinstance(rec, dict) and "output" in rec and set(rec) <= {"idx", "output"}:
                if rec.get("idx", lineno) != lineno:
                    raise ValueError(f"{path}: line {lineno} carries idx {rec['idx']} (order broken)")
                raws.append(rec["output"])
            else:
                raws.append(line)
    if len(raws) != n_expected:
        raise ValueError(f"{path}: expected {n_expected} lines, found {len(raws)}")
    return raws


# ----------------------------------------------------------------------------- CLI
def print_report(name, res):
    inv = res["invalid"]
    print(f"\n=== {name} ===")
    print(f"rows: {res['n_rows']} | invalid outputs: {inv['count']} ({inv['share']:.2%}) {inv['reasons']}")
    print(f"{'':<11}{'P':>8}{'R':>8}{'F1':>8}   F1 95% CI")
    for g in GROUPS:
        m = res["normalised"][g]
        lo, hi = m["f1_ci95"]
        print(f"{g:<11}{m['precision']:>8.4f}{m['recall']:>8.4f}{m['f1']:>8.4f}   [{lo:.4f}, {hi:.4f}]")
    print(f"strict (no normalisation) overall F1: {res['strict']['overall']['f1']:.4f} | "
          f"type-ignoring overall F1: {res['untyped_overall']['f1']:.4f}")
    pe = res["pred_entities"]
    print(f"predicted entities: {pe['total']} ({pe['not_in_sentence']} not found in their sentence)")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Score a predictions file against the cleaned test gold.")
    ap.add_argument("--pred", required=True, help="predictions .jsonl, one line per test row")
    ap.add_argument("--name", required=True, help="run name; output goes to outputs/scores_<name>.json")
    ap.add_argument("--gold", default="data/processed/test_gold.jsonl")
    ap.add_argument("--baseline", help="predictions of a second system; adds a paired bootstrap")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    gold = load_gold(args.gold)
    n = len(gold)
    idx = boot_indices(n, args.n_boot, args.seed)
    res = score_run(gold, load_predictions(args.pred, n), idx)
    res["settings"] = {"pred_file": args.pred, "gold_file": args.gold, "n_boot": args.n_boot,
                       "seed": args.seed, "ci": "percentile 95%"}
    print_report(args.name, res)

    if args.baseline:
        base = score_run(gold, load_predictions(args.baseline, n), idx)
        delta = paired_delta(base["_rows_norm"], res["_rows_norm"], idx)
        res["paired_vs_baseline"] = {"baseline_file": args.baseline, "delta_f1": delta}
        print(f"\nPaired bootstrap, {args.name} minus baseline (F1):")
        for g in GROUPS:
            d = delta[g]
            print(f"{g:<11} delta {d['delta_f1']:+.4f}   95% CI [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"
                  f"   share of resamples with delta <= 0: {d['share_resamples_delta_le_0']:.4f}")

    out = Path("outputs") / f"scores_{args.name}.json"
    out.parent.mkdir(exist_ok=True)
    dump = {k: v for k, v in res.items() if not k.startswith("_")}
    out.write_text(json.dumps(dump, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()