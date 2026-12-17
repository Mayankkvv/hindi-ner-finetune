"""What exactly went wrong in the baseline? Invalid outputs and entity text that is not in the sentence."""
import json
import sys
from collections import Counter

from src.score import load_gold, load_predictions, norm_text, parse_output

sys.stdout.reconfigure(encoding="utf-8")

gold = load_gold("data/processed/test_gold.jsonl")
raws = load_predictions("outputs/baseline/test_few_shot.jsonl", len(gold))

reasons, shown, bad_types, unseen = Counter(), Counter(), Counter(), []
for i, (g, raw) in enumerate(zip(gold, raws)):
    ents, err = parse_output(raw)
    if err:
        reasons[err] += 1
        if err == "bad_entity_type":
            try:
                for e in json.loads(raw)["entities"]:
                    if isinstance(e, dict) and e.get("type") not in ("PER", "ORG", "LOC"):
                        bad_types[str(e.get("type"))] += 1
            except (ValueError, KeyError, TypeError):
                pass
        if shown[err] < 4:
            shown[err] += 1
            print(f"[row {i}] {err}: {raw[:160]!r}")
        continue
    sentence = norm_text(g["sentence"])
    unseen += [(i, t) for t, _ in ents if norm_text(t) not in sentence]

print("\ninvalid by reason:", dict(reasons))
print("type strings used in bad_entity_type rows:", dict(bad_types.most_common(10)))
print(f"entities not found in their sentence: {len(unseen)}; first 8:")
for i, t in unseen[:8]:
    print(f"  row {i}: {t}")