"""Tally the manual review of the error sample (Part 4, item 5).

Reads outputs/error_sample.md after the "your check" lines have been filled in
by hand and counts: how often the automatic kind was judged right, and who was
judged right (M = model, G = gold, A = ambiguous), overall and per kind.
Fails loudly if any item is still blank, so a half-finished review can never
be reported as complete.

    python -m src.review_tally
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HEADER = re.compile(r"^## (\d+)\. row (\d+) \| automatic kind: (.+)$")
CHECK = re.compile(
    r"your check ->.*?\(Y/N; if N, the right kind\):\s*(.*?)\s*\|\s*"
    r"who is right\? \(M/G/A\):\s*(\S*)\s*$"
)
VERDICTS = ("G", "M", "A")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def parse_review(text: str) -> list[dict]:
    """Return one dict per item: n, row, kind, kind_ok, verdict. Raises on blanks."""
    items: list[dict] = []
    current: dict | None = None
    for line in text.splitlines():
        m = HEADER.match(line.strip())
        if m:
            current = {
                "n": int(m.group(1)),
                "row": int(m.group(2)),
                "kind": m.group(3).split(" / ")[0].strip(),
                "kind_ok": None,
                "verdict": None,
            }
            items.append(current)
            continue
        c = CHECK.search(line)
        if c and current is not None:
            current["kind_ok"] = c.group(1).strip().upper().startswith("Y")
            current["verdict"] = c.group(2).strip().upper()
    bad = [i["n"] for i in items if i["verdict"] not in VERDICTS or not i["kind_ok"] is not None and False]
    bad = [i["n"] for i in items if i["verdict"] not in VERDICTS or i["kind_ok"] is None]
    if bad:
        raise ValueError(f"items not filled in correctly (need Y/N and M/G/A): {bad}")
    return items


def summarise(items: list[dict]) -> dict:
    n = len(items)
    verdicts = Counter(i["verdict"] for i in items)
    by_kind: dict[str, Counter] = defaultdict(Counter)
    for i in items:
        by_kind[i["kind"]][i["verdict"]] += 1
    m, a = verdicts["M"], verdicts["A"]
    return {
        "n_items": n,
        "kind_ok": sum(i["kind_ok"] for i in items),
        "verdicts": {v: verdicts[v] for v in VERDICTS},
        "gold_wrong_M": {"k": m, "n": n, "wilson95": wilson(m, n)},
        "not_clean_M_plus_A": {"k": m + a, "n": n, "wilson95": wilson(m + a, n)},
        "by_kind": {
            k: {"n": sum(c.values()), **{v: c[v] for v in VERDICTS}}
            for k, c in sorted(by_kind.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="outputs/error_sample.md")
    ap.add_argument("--out", default="outputs/error_review.json")
    args = ap.parse_args()

    items = parse_review(Path(args.sample).read_text(encoding="utf-8"))
    s = summarise(items)

    def pct(d: dict) -> str:
        lo, hi = d["wilson95"]
        return f"{d['k']}/{d['n']} = {100 * d['k'] / d['n']:.1f}%  (95% Wilson {100 * lo:.1f}%-{100 * hi:.1f}%)"

    v = s["verdicts"]
    print(f"Reviewed items: {s['n_items']}")
    print(f"Kind judged correct: {s['kind_ok']} / {s['n_items']}")
    print(f"Who is right: G (gold right) {v['G']} | M (model right) {v['M']} | A (ambiguous) {v['A']}")
    print(f"Gold wrong (M): {pct(s['gold_wrong_M'])}")
    print(f"Not a clean model mistake (M+A): {pct(s['not_clean_M_plus_A'])}")
    print()
    print(f"{'kind':<20}{'n':>4}{'G':>5}{'M':>5}{'A':>5}")
    for k, d in s["by_kind"].items():
        print(f"{k:<20}{d['n']:>4}{d['G']:>5}{d['M']:>5}{d['A']:>5}")

    Path(args.out).write_text(
        json.dumps({"items": items, "summary": s}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())