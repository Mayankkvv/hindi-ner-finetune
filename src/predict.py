"""Part 4 (GPU half): run a fine-tuned adapter on the test split; save raw outputs and cost numbers.

Reads only the test SENTENCES to generate. (The gold labels are read once at the end for a quick printed view; the
official scoring is done locally with src/score.py.) Greedy decoding, fp16, fixed batch size. Empty test rows are not
sent to the model: they get {"entities": []} by construction, exactly as in the baseline.

The adapter is loaded from the Hub (or a local folder), so the same command reproduces the test scores from the
published adapter.

Usage: python -m src.predict --adapter Mayank2803/Llama-3.2-1B-Hindi-NER-LoRA --subfolder best_checkpoint --name main
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import peft
import torch
import transformers
from huggingface_hub import HfApi
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.ft_data import render_prompt
from src.prompts import CHAT_DATE_STRING, FT_PROMPT_VERSION
from src.score import boot_indices, load_gold, score_run

sys.stdout.reconfigure(encoding="utf-8")

EMPTY_OUTPUT = '{"entities": []}'


def load_base(repo):
    try:
        return AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float16, device_map={"": 0})
    except TypeError:  # older transformers
        return AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float16, device_map={"": 0})


def generate(model, tok, sentences, batch_size, max_new_tokens, desc):
    """Greedy generation, batched and sorted by prompt length. Returns (outputs in input order, answer tokens, n hitting the limit)."""
    prompts = [render_prompt(tok, s) for s in sentences]
    lengths = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: lengths[i])
    outputs, n_new, hit = [None] * len(prompts), [0] * len(prompts), 0
    for b in tqdm(range(0, len(order), batch_size), desc=desc):
        idxs = order[b:b + batch_size]
        enc = tok([prompts[i] for i in idxs], add_special_tokens=False, return_tensors="pt",
                  padding=True).to("cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(new, skip_special_tokens=True)
        counts = (new != tok.pad_token_id).sum(dim=1).tolist()
        for i, t, c in zip(idxs, texts, counts):
            outputs[i], n_new[i] = t, c
            hit += int(c >= max_new_tokens)
    return outputs, n_new, hit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="Hub repo id or local folder of the LoRA adapter")
    ap.add_argument("--subfolder", default="", help="folder inside the adapter repo, e.g. best_checkpoint")
    ap.add_argument("--name", required=True, help="run name; output goes to outputs/predictions/<name>/")
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--gold", default="data/processed/test_gold.jsonl")
    ap.add_argument("--out-dir", default="outputs/predictions")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")
    out = Path(args.out_dir) / args.name
    out.mkdir(parents=True, exist_ok=True)

    gold = load_gold(args.gold)
    sentences = [g["sentence"] for g in gold]
    run_idx = [i for i, s in enumerate(sentences) if s.strip()]
    print(f"test rows {len(sentences)}: {len(run_idx)} sent to the model, {len(sentences) - len(run_idx)} empty rows "
          f"answered by rule | adapter {args.adapter} {args.subfolder} | prompt {FT_PROMPT_VERSION}")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # generation: real text must end where the model starts writing
    base = load_base(args.model)
    model = (PeftModel.from_pretrained(base, args.adapter, subfolder=args.subfolder) if args.subfolder
             else PeftModel.from_pretrained(base, args.adapter)).eval()

    # warm-up (CUDA kernels, not counted in the timing)
    generate(model, tok, [sentences[i] for i in run_idx[:2]], 2, 8, "warm-up")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    outs, n_new, hit = generate(model, tok, [sentences[i] for i in run_idx], args.batch_size,
                                args.max_new_tokens, f"test {args.name}")
    torch.cuda.synchronize()
    seconds = time.time() - t0

    raws = [EMPTY_OUTPUT] * len(sentences)
    for i, o in zip(run_idx, outs):
        raws[i] = o
    with open(out / "raw_test.jsonl", "w", encoding="utf-8") as f:
        for i, o in enumerate(raws):
            f.write(json.dumps({"idx": i, "output": o}, ensure_ascii=False) + "\n")

    res = score_run(gold, raws, boot_indices(len(gold), 200, 0))
    o = res["normalised"]["overall"]
    print(f"\n[{args.name}] {seconds:.1f}s for {len(run_idx)} sentences ({seconds / len(run_idx):.3f} s/sentence) | "
          f"hit token limit {hit} | peak memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print(f"quick view only (official scoring is done locally, and no decision is made from this): "
          f"F1 {o['f1']:.4f} (P {o['precision']:.4f}, R {o['recall']:.4f}) | "
          f"invalid {res['invalid']['share']:.1%} {res['invalid']['reasons']}")

    sent_tokens = [len(tok(sentences[i], add_special_tokens=False)["input_ids"]) for i in run_idx]
    is_hub = not Path(args.adapter).exists()
    info = {
        "name": args.name, "adapter": args.adapter, "subfolder": args.subfolder,
        "adapter_revision": HfApi().model_info(args.adapter).sha if is_hub else "local folder",
        "model": args.model, "model_revision": HfApi().model_info(args.model).sha,
        "prompt_version": FT_PROMPT_VERSION, "chat_date_string": CHAT_DATE_STRING,
        "test": {
            "rows": len(sentences), "sent_to_model": len(run_idx), "empty_rows_by_rule": len(sentences) - len(run_idx),
            "generation_seconds": round(seconds, 1), "seconds_per_sentence": round(seconds / len(run_idx), 4),
            "outputs_hitting_token_limit": hit,
            "tokens_per_sentence_mean": round(float(np.mean(sent_tokens)), 2),
            "tokens_per_sentence_median": float(np.median(sent_tokens)),
            "tokens_per_sentence_p95": float(np.percentile(sent_tokens, 95)),
            "answer_tokens_mean": round(float(np.mean(n_new)), 2),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        },
        "generation": {"greedy": True, "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens,
                       "dtype": "float16 (autocast), adapter not merged", "sorted_by_prompt_length": True},
        "environment": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                        "transformers": transformers.__version__, "peft": peft.__version__},
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out}/raw_test.jsonl and run_info.json")


if __name__ == "__main__":
    main()