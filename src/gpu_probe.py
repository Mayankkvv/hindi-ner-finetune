"""GPU feasibility probe: which candidate models train and generate sanely in fp16 on THIS GPU?

Per candidate: load in fp16 -> forward-pass numerics (is the loss finite? largest activation vs the
fp16 limit 65504) -> generation with the un-tuned model -> a short LoRA training loop with fp16
autocast + GradScaler (speed, memory, skipped steps). Uses TRAIN sentences only.

Run on a GPU machine (Colab/Kaggle):   python -m src.gpu_probe
Output: console summary + outputs/gpu_probe_<gpu>.json
"""
import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path

import peft
import torch
import transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.model_candidates import sample_train
from src.ner_utils import bio_to_entities, dumps, sentence_text, to_target

sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_MODELS = [
    "meta-llama/Llama-3.2-1B-Instruct",
    "google/gemma-3-1b-it",
    "Qwen/Qwen3.5-0.8B",
    "Qwen/Qwen2.5-1.5B-Instruct",
]
PROMPT = ("Extract the named entities (PER, ORG, LOC) from the Hindi sentence below. "
          "Answer only with JSON.\nSentence: {s}\nAnswer: ")
BATCH, MAXLEN, N_STEPS, WARMUP, N_GEN, GEN_TOKENS = 4, 384, 20, 3, 8, 64
FP16_MAX = 65504.0


def build_examples(tok, rows):
    """(input_ids, labels, prompt_text). Prompt and target are tokenised SEPARATELY and concatenated,
    so there is no token merging across the boundary; the loss is on the target only."""
    examples, truncated = [], 0
    for r in rows:
        prompt = PROMPT.format(s=sentence_text(r["tokens"]))
        target = dumps(to_target(bio_to_entities(r["tokens"], r["tags"])))
        p_ids = tok(prompt, add_special_tokens=True)["input_ids"]
        t_ids = tok(target, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ids, labels = p_ids + t_ids, [-100] * len(p_ids) + t_ids
        if len(ids) > MAXLEN:
            truncated += 1
            ids, labels = ids[:MAXLEN], labels[:MAXLEN]
        examples.append((ids, labels, prompt))
    return examples, truncated


def make_batch(examples, pad_id):
    n, L = len(examples), max(len(e[0]) for e in examples)
    ids = torch.full((n, L), pad_id, dtype=torch.long)
    lab = torch.full((n, L), -100, dtype=torch.long)
    att = torch.zeros((n, L), dtype=torch.long)
    for k, (i, l, _) in enumerate(examples):
        ids[k, :len(i)], lab[k, :len(l)], att[k, :len(i)] = torch.tensor(i), torch.tensor(l), 1
    return {"input_ids": ids, "attention_mask": att, "labels": lab}


def load_model(repo):
    try:
        return AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float16, device_map={"": 0})
    except TypeError:  # older transformers
        return AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float16, device_map={"": 0})


def probe_one(repo, rows):
    res = {}
    tok = AutoTokenizer.from_pretrained(repo)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    examples, res["truncated_of_16"] = build_examples(tok, rows[:16])
    batches = [make_batch(examples[i:i + BATCH], tok.pad_token_id) for i in range(0, 16, BATCH)]
    dev = torch.device("cuda")

    t0 = time.time()
    model = load_model(repo)
    res["load_seconds"] = round(time.time() - t0, 1)
    res["loaded_params"] = sum(p.numel() for p in model.parameters())
    res["gpu_gb_after_load"] = round(torch.cuda.memory_allocated() / 1e9, 2)

    # 1) Forward numerics in fp16
    model.eval()
    with torch.no_grad():
        out = model(**{k: v.to(dev) for k, v in batches[0].items()}, output_hidden_states=True)
    res["forward_loss"] = round(out.loss.item(), 4)
    res["forward_loss_finite"] = bool(torch.isfinite(out.loss).item())
    res["logits_all_finite"] = bool(torch.isfinite(out.logits).all().item())
    res["max_abs_activation"] = round(max(h.abs().max().item() for h in out.hidden_states), 1)
    res["share_of_fp16_limit"] = round(res["max_abs_activation"] / FP16_MAX, 3)
    del out

    # 2) Generation with the UN-TUNED model (batched, left padding)
    try:
        tok.padding_side = "left"
        enc = tok([e[2] for e in examples[:N_GEN]], return_tensors="pt", padding=True).to(dev)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=GEN_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize()
        new_tokens = gen[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(new_tokens, skip_special_tokens=True)
        res["gen_tokens_per_sec"] = round(int((new_tokens != tok.pad_token_id).sum()) / (time.time() - t0), 1)
        res["gen_empty_outputs"] = sum(not t.strip() for t in texts)
        res["gen_sample_output"] = texts[0][:200]
    except Exception as e:  # noqa: BLE001
        res["gen_error"] = f"{type(e).__name__}: {str(e)[:150]}"
    tok.padding_side = "right"

    # 3) Short LoRA training loop with fp16 autocast + GradScaler
    try:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                                                 target_modules="all-linear", task_type="CAUSAL_LM"))
        model.config.use_cache = False
        params = [p for p in model.parameters() if p.requires_grad]
        res["trainable_params"] = sum(p.numel() for p in params)
        res["lora_param_dtype"] = str(params[0].dtype)
        opt = torch.optim.AdamW(params, lr=2e-4)
        scaler = torch.amp.GradScaler("cuda")
        model.train()
        torch.cuda.reset_peak_memory_stats()
        losses, nonfinite, skipped, n_tok, t_start = [], 0, 0, 0, None
        for step in range(N_STEPS):
            batch = {k: v.to(dev) for k, v in batches[step % len(batches)].items()}
            if step == WARMUP:
                torch.cuda.synchronize()
                t_start, n_tok = time.time(), 0
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**batch).loss
            nonfinite += int(not torch.isfinite(loss).item())
            losses.append(round(loss.item(), 4))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped += int(scaler.get_scale() < before)
            opt.zero_grad(set_to_none=True)
            n_tok += int(batch["attention_mask"].sum())
        torch.cuda.synchronize()
        res["train_tokens_per_sec"] = round(n_tok / (time.time() - t_start), 1)
        res["train_peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        res["train_nonfinite_losses"], res["train_skipped_steps"] = nonfinite, skipped
        res["train_final_grad_scale"] = scaler.get_scale()
        res["train_losses"] = losses
    except Exception as e:  # noqa: BLE001
        res["train_error"] = f"{type(e).__name__}: {str(e)[:200]}"

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU, then re-run.")

    props = torch.cuda.get_device_properties(0)
    env = {
        "gpu": props.name, "gpu_memory_gb": round(props.total_memory / 1e9, 1),
        "compute_capability": f"{props.major}.{props.minor}",
        "native_bf16": props.major >= 8,
        "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
    }
    print("ENVIRONMENT:", json.dumps(env, indent=2))
    rows = sample_train(2000, 0)[:16]

    results = {}
    for repo in args.models:
        print(f"\n--- probing {repo} ---")
        try:
            results[repo] = probe_one(repo, rows)
        except Exception as e:  # noqa: BLE001
            results[repo] = {"fatal_error": f"{type(e).__name__}: {str(e)[:300]}"}
            gc.collect()
            torch.cuda.empty_cache()
        print(json.dumps({k: v for k, v in results[repo].items() if k != "train_losses"}, indent=2, ensure_ascii=False))
        if "train_losses" in results[repo]:
            print("train losses:", results[repo]["train_losses"])

    print("\n=== SUMMARY (fp16, batch 4, max length 384, LoRA r=16 on all linear layers) ===")
    print(f"{'model':<34}{'fwd ok':>7}{'max act':>9}{'gen tok/s':>10}{'train tok/s':>12}{'peak GB':>8}{'skipped':>8}{'nonfin':>7}")
    for repo, r in results.items():
        if "fatal_error" in r:
            print(f"{repo:<34}  FATAL {r['fatal_error'][:90]}")
            continue
        print(f"{repo:<34}{str(r.get('forward_loss_finite') and r.get('logits_all_finite')):>7}"
              f"{r.get('max_abs_activation', '-'):>9}{r.get('gen_tokens_per_sec', 'ERR'):>10}"
              f"{r.get('train_tokens_per_sec', 'ERR'):>12}{r.get('train_peak_gpu_gb', '-'):>8}"
              f"{r.get('train_skipped_steps', '-'):>8}{r.get('train_nonfinite_losses', '-'):>7}")

    out = Path("outputs") / f"gpu_probe_{re.sub(r'[^A-Za-z0-9]+', '_', env['gpu']).strip('_')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"environment": env, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()