"""Part 1: baseline. Run the UN-tuned model with a prompt and save the raw outputs.

Variants (same instructions; the only difference is the examples):
  zero_shot : instructions only
  few_shot  : instructions + worked examples from TRAIN (outputs/fewshot_examples.json)
The variant is chosen on a 200-sentence VALIDATION dev set (test sentences removed), never on test, by a
rule fixed in advance: highest dev F1 (official matching), ties -> fewer invalid outputs, ties -> few_shot.
The chosen variant is then run ONCE on the test split. Empty test sentences are not sent to the model:
they get {"entities": []} by construction.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from huggingface_hub import HfApi
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.ner_utils import bio_to_entities, read_split, sentence_text, to_target
from src.prompts import PROMPT_VERSION, build_messages
from src.score import boot_indices, load_gold, score_run

sys.stdout.reconfigure(encoding="utf-8")

EMPTY_OUTPUT = '{"entities": []}'


def load_model(repo):
    try:
        return AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float16, device_map={"": 0})
    except TypeError:  # older transformers
        return AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float16, device_map={"": 0})


def load_dev(val_path, test_sentences, n, seed):
    """n random validation rows whose sentence does NOT appear in test. Gold = decoded val labels."""
    pool, removed = [], 0
    for r in read_split(val_path):
        if not r["tokens"]:
            continue
        sentence = sentence_text(r["tokens"])
        if sentence in test_sentences:
            removed += 1
            continue
        pool.append({"idx": r["idx"], "sentence": sentence,
                     "gold": to_target(bio_to_entities(r["tokens"], r["tags"]))})
    random.Random(seed).shuffle(pool)
    return pool[:n], removed


def generate(model, tok, sentences, shots, batch_size, max_new_tokens, desc):
    """Greedy generation, batched, sorted by prompt length. Returns (outputs in input order, n hitting the limit)."""
    prompts = [
        tok.apply_chat_template(build_messages(s, shots), add_generation_prompt=True, tokenize=False,
                                date_string="26 Jul 2024")
        for s in sentences
    ]
    lengths = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: lengths[i])
    outputs, hit = [None] * len(prompts), 0
    for b in tqdm(range(0, len(order), batch_size), desc=desc):
        idxs = order[b:b + batch_size]
        enc = tok([prompts[i] for i in idxs], add_special_tokens=False, return_tensors="pt",
                  padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(new, skip_special_tokens=True)
        counts = (new != tok.pad_token_id).sum(dim=1).tolist()
        for i, t, c in zip(idxs, texts, counts):
            outputs[i] = t
            hit += int(c >= max_new_tokens)
    return outputs, hit


def write_jsonl(path, outputs):
    with open(path, "w", encoding="utf-8") as f:
        for i, o in enumerate(outputs):
            f.write(json.dumps({"idx": i, "output": o}, ensure_ascii=False) + "\n")


def summarise(res, hit):
    o = res["normalised"]["overall"]
    return {"precision": o["precision"], "recall": o["recall"], "f1": o["f1"],
            "invalid_share": res["invalid"]["share"], "invalid_reasons": res["invalid"]["reasons"],
            "outputs_hitting_token_limit": hit}


def pick_variant(dev_scores):
    """Rule fixed in advance: highest F1, then fewer invalid outputs, then few_shot."""
    return max(dev_scores, key=lambda v: (dev_scores[v]["f1"], -dev_scores[v]["invalid_share"], v == "few_shot"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--n-dev", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out-dir", default="outputs/baseline")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    shots = json.loads(Path("outputs/fewshot_examples.json").read_text(encoding="utf-8"))["examples"]
    test_gold = load_gold("data/processed/test_gold.jsonl")
    test_sentences = {g["sentence"] for g in test_gold}
    val_path = next(p for p in Path("data/raw/hi").rglob("hi_val.json") if not p.name.startswith("._"))
    dev, removed = load_dev(val_path, test_sentences, args.n_dev, args.seed)
    print(f"Dev set: {len(dev)} validation sentences ({removed} validation rows removed because they also "
          f"appear in test); {len(shots)} few-shot examples; prompt {PROMPT_VERSION}")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = load_model(args.model).eval()

    # ---- choose the prompt variant on the dev set ----
    dev_idx = boot_indices(len(dev), 200, 0)
    dev_scores = {}
    for variant, variant_shots in (("zero_shot", None), ("few_shot", shots)):
        torch.cuda.synchronize()
        t0 = time.time()
        outputs, hit = generate(model, tok, [d["sentence"] for d in dev], variant_shots,
                                args.batch_size, args.max_new_tokens, f"dev {variant}")
        torch.cuda.synchronize()
        write_jsonl(out / f"dev_{variant}.jsonl", outputs)
        dev_scores[variant] = summarise(score_run(dev, outputs, dev_idx), hit)
        dev_scores[variant]["seconds"] = round(time.time() - t0, 1)
        s = dev_scores[variant]
        print(f"[dev {variant}] F1 {s['f1']:.4f} (P {s['precision']:.4f}, R {s['recall']:.4f}) | invalid "
              f"{s['invalid_share']:.1%} {s['invalid_reasons']} | hit token limit {hit} | {s['seconds']}s")

    chosen = pick_variant(dev_scores)
    print(f"\nCHOSEN VARIANT (rule fixed in advance, decided on validation only): {chosen}\n")

    # ---- run the chosen variant ONCE on test ----
    sentences = [g["sentence"] for g in test_gold]
    run_idx = [i for i, s in enumerate(sentences) if s.strip()]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    outs, hit = generate(model, tok, [sentences[i] for i in run_idx], shots if chosen == "few_shot" else None,
                         args.batch_size, args.max_new_tokens, f"test {chosen}")
    torch.cuda.synchronize()
    test_seconds = time.time() - t0
    raws = [EMPTY_OUTPUT] * len(sentences)
    for i, o in zip(run_idx, outs):
        raws[i] = o
    write_jsonl(out / f"test_{chosen}.jsonl", raws)

    res = score_run(test_gold, raws, boot_indices(len(test_gold), 200, 0))
    o = res["normalised"]["overall"]
    print(f"\n[test {chosen}] {len(run_idx)} sentences sent to the model, {len(sentences) - len(run_idx)} empty "
          f"rows answered by rule | {test_seconds:.1f}s | hit token limit {hit}")
    print(f"quick view only (official scoring is done locally): F1 {o['f1']:.4f} (P {o['precision']:.4f}, "
          f"R {o['recall']:.4f}) | invalid {res['invalid']['share']:.1%} {res['invalid']['reasons']}")

    tok_counts = [len(tok(sentences[i], add_special_tokens=False)["input_ids"]) for i in run_idx]
    info = {
        "model": args.model,
        "model_revision": HfApi().model_info(args.model).sha,
        "prompt_version": PROMPT_VERSION,
        "dev": {"n": len(dev), "rows_removed_for_test_overlap": removed, "scores": dev_scores},
        "chosen_variant": chosen,
        "fewshot_train_row_ids": [s["train_row_idx"] for s in shots] if chosen == "few_shot" else [],
        "test": {
            "rows": len(sentences), "sent_to_model": len(run_idx), "empty_rows_by_rule": len(sentences) - len(run_idx),
            "generation_seconds": round(test_seconds, 1), "outputs_hitting_token_limit": hit,
            "tokens_per_sentence_mean": round(float(np.mean(tok_counts)), 2),
            "tokens_per_sentence_median": float(np.median(tok_counts)),
            "tokens_per_sentence_p95": float(np.percentile(tok_counts, 95)),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        },
        "generation": {"greedy": True, "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens,
                       "dtype": "float16", "sorted_by_prompt_length": True},
        "environment": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                        "transformers": transformers.__version__},
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out}/run_info.json, dev_*.jsonl and test_{chosen}.jsonl")


if __name__ == "__main__":
    main()