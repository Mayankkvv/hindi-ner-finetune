"""Run the scorer on the real gold file with fake predictions whose scores are known in advance."""
import json
import sys
from pathlib import Path

from src.ner_utils import dumps
from src.score import boot_indices, load_gold, load_predictions, score_run

GOLD = Path("data/processed/test_gold.jsonl")
OUT_DIR = Path("data/processed/sanity")


def write_preds(name, outputs):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for i, o in enumerate(outputs):
            f.write(json.dumps({"idx": i, "output": o}, ensure_ascii=False) + "\n")
    return path


def near(a, b, tol=1e-3):
    return abs(a - b) <= tol


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    gold = load_gold(GOLD)
    n = len(gold)
    idx = boot_indices(n, 1000, 0)

    perfect = [dumps(g["gold"]) for g in gold]
    relabel = [dumps({"entities": [{"text": e["text"], "type": "ORG" if e["type"] == "PER" else e["type"]}
                                   for e in g["gold"]["entities"]]}) for g in gold]
    scenarios = {
        "perfect": perfect,
        "empty": ['{"entities": []}'] * n,
        "garbage": ["blah blah"] * n,
        "half_garbage": [p if i % 2 == 0 else "blah blah" for i, p in enumerate(perfect)],
        "relabel_PER_as_ORG": relabel,
    }

    res = {}
    print(f"{'scenario':<20}{'invalid':>8}{'P':>9}{'R':>9}{'F1':>9}{'untypedF1':>11}")
    for name, outputs in scenarios.items():
        path = write_preds(name, outputs)
        res[name] = score_run(gold, load_predictions(path, n), idx)
        o = res[name]["normalised"]["overall"]
        print(f"{name:<20}{res[name]['invalid']['count']:>8}{o['precision']:>9.4f}{o['recall']:>9.4f}"
              f"{o['f1']:>9.4f}{res[name]['untyped_overall']['f1']:>11.4f}")

    rl = res["relabel_PER_as_ORG"]["normalised"]
    print(f"\nrelabel: ORG precision = {rl['ORG']['precision']:.4f}, PER recall = {rl['PER']['recall']:.4f}")

    ov = lambda k, m: res[k]["normalised"]["overall"][m]
    assert ov("perfect", "f1") == 1.0 and res["perfect"]["normalised"]["overall"]["f1_ci95"] == [1.0, 1.0]
    assert ov("empty", "f1") == 0.0 and res["empty"]["invalid"]["count"] == 0
    assert res["garbage"]["invalid"]["count"] == n and ov("garbage", "recall") == 0.0
    assert res["half_garbage"]["invalid"]["count"] == n // 2 and ov("half_garbage", "precision") == 1.0
    assert 0.45 < ov("half_garbage", "recall") < 0.55
    assert near(ov("relabel_PER_as_ORG", "f1"), 0.5905) and res["relabel_PER_as_ORG"]["untyped_overall"]["f1"] == 1.0
    assert near(rl["ORG"]["precision"], 0.3992) and rl["PER"]["recall"] == 0.0
    print("\nALL SANITY CHECKS PASSED")


if __name__ == "__main__":
    main()