"""Compare candidate base models: Hub facts + how efficiently each tokenizer handles Hindi.

Uses a fixed random sample of TRAIN sentences (never test) so that model selection
does not touch the test split.

Output: console tables + outputs/model_candidates.json
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi
from transformers import AutoTokenizer

from src.ner_utils import bio_to_entities, clean_row, dumps, sentence_text, to_target

# Hindi text in a Windows console needs UTF-8 output.
sys.stdout.reconfigure(encoding="utf-8")

CANDIDATES = [
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3.5-0.8B",
    "meta-llama/Llama-3.2-1B-Instruct",
    "google/gemma-3-1b-it",
]
N_SAMPLE, SEED = 2000, 0
OUT = Path("outputs/model_candidates.json")


def sample_train(n_sample: int, seed: int) -> list:
    """Random sample of cleaned TRAIN rows, reproducible from (seed, n_sample)."""
    path = next(p for p in Path("data/raw/hi").rglob("hi_train.json") if not p.name.startswith("._"))
    with open(path, encoding="utf-8") as f:
        n_lines = sum(1 for _ in f)
    chosen = set(random.Random(seed).sample(range(n_lines), n_sample))
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in chosen:
                row = json.loads(line)
                tokens, tags = clean_row(row["words"], row["ner"])
                if tokens:
                    rows.append({"idx": i, "tokens": tokens, "tags": tags})
    return rows


def hub_facts(api: HfApi, repo: str) -> dict:
    info = api.model_info(repo)
    st = getattr(info, "safetensors", None)
    card = info.card_data.to_dict() if info.card_data else {}
    return {
        "revision_sha": info.sha,
        "safetensors_total_params": st.total if st else None,
        "license": card.get("license"),
        "license_name": card.get("license_name"),
        "gated": info.gated,
    }


def tokenizer_stats(tok, texts: list, targets: list) -> dict:
    enc = tok(texts, add_special_tokens=False)["input_ids"]
    tgt = tok(targets, add_special_tokens=False)["input_ids"]
    n_tok = np.array([len(x) for x in enc])
    n_words = np.array([len(t.split()) for t in texts])
    n_chars = np.array([len(t) for t in texts])
    exact = sum(
        tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False) == t
        for ids, t in zip(enc, texts)
    )
    return {
        "vocab_size": len(tok),
        "tokens_per_sentence_mean": round(float(n_tok.mean()), 2),
        "tokens_per_sentence_median": float(np.median(n_tok)),
        "tokens_per_sentence_p95": float(np.percentile(n_tok, 95)),
        "tokens_per_word": round(float(n_tok.sum() / n_words.sum()), 3),
        "chars_per_token": round(float(n_chars.sum() / n_tok.sum()), 3),
        "target_json_tokens_mean": round(float(np.mean([len(x) for x in tgt])), 2),
        "roundtrip_exact_share": round(exact / len(texts), 4),
    }


def main() -> None:
    rows = sample_train(N_SAMPLE, SEED)
    texts = [sentence_text(r["tokens"]) for r in rows]
    targets = [dumps(to_target(bio_to_entities(r["tokens"], r["tags"]))) for r in rows]
    print(f"Sample: {len(rows)} cleaned train sentences (seed {SEED}); "
          f"mean {np.mean([len(t.split()) for t in texts]):.1f} words per sentence\n")

    api = HfApi()
    results = {}
    for repo in CANDIDATES:
        res = {}
        try:
            res["hub"] = hub_facts(api, repo)
        except Exception as e:  # noqa: BLE001
            res["hub_error"] = f"{type(e).__name__}: {str(e)[:150]}"
        try:
            tok = AutoTokenizer.from_pretrained(repo)
            res["tokenizer"] = tokenizer_stats(tok, texts, targets)
        except Exception as e:  # noqa: BLE001
            res["tokenizer_error"] = f"{type(e).__name__}: {str(e)[:150]}"
        results[repo] = res
        print(f"done: {repo}")

    print("\n=== Hub facts (use the MODEL CARD's stated total in the report; this is the Hub's exact count) ===")
    print(f"{'model':<36}{'total params':>16}  {'licence':<12}{'gated'}")
    for repo, r in results.items():
        if "hub" in r:
            h = r["hub"]
            total = f"{h['safetensors_total_params'] / 1e9:.3f}B" if h["safetensors_total_params"] else "n/a"
            print(f"{repo:<36}{total:>16}  {str(h['license']):<12}{h['gated']}")
        else:
            print(f"{repo:<36}  {r['hub_error']}")

    print("\n=== Hindi tokenizer efficiency on the same 2,000 train sentences ===")
    print(f"{'model':<36}{'vocab':>8}{'tok/sent':>10}{'p95':>6}{'tok/word':>10}{'chr/tok':>9}"
          f"{'JSON tok':>10}{'roundtrip':>11}{'cost vs best':>14}")
    ok = {k: v["tokenizer"] for k, v in results.items() if "tokenizer" in v}
    best = min(v["tokens_per_sentence_mean"] for v in ok.values()) if ok else 1
    for repo, r in results.items():
        if "tokenizer" in r:
            s = r["tokenizer"]
            print(f"{repo:<36}{s['vocab_size']:>8}{s['tokens_per_sentence_mean']:>10.1f}"
                  f"{s['tokens_per_sentence_p95']:>6.0f}{s['tokens_per_word']:>10.2f}{s['chars_per_token']:>9.2f}"
                  f"{s['target_json_tokens_mean']:>10.1f}{s['roundtrip_exact_share']:>11.2%}"
                  f"{s['tokens_per_sentence_mean'] / best:>13.2f}x")
        else:
            print(f"{repo:<36}  {r['tokenizer_error']}")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(
        json.dumps({"sample": {"split": "train", "n": len(rows), "seed": SEED}, "candidates": results},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()